import os
import time
import uuid
import dotenv
from llamacpp_client import ChatLlamaCppServer, load_models, set_alias_map
from langchain_core.messages import HumanMessage
from log import Logger

from Evaluation.Utils.dataset_manager import DatasetManager
from Evaluation.Utils.evidence import EvidencePools, bm25_top
from Evaluation.Utils.run_helpers import pause, retrieval_top_n, save_no_evidence_result
from Utils.prompt_manager import get_dataset_response_format_instructions
from Database.data_entities import Claim, Answer, Experiment

dotenv.load_dotenv("key.env", override=False)

model_alias = os.getenv("LLM_MODEL_ALIAS", "meta-llama-3")
model_port = int(os.getenv("LLM_MODEL_PORT", "8080"))

print(f"[Backend] Connecting to local llama.cpp server on port {model_port}...")
set_alias_map({model_alias: model_port})
load_models([model_alias])

# Configuration
logger = Logger("SparseRAG-Controlled").get_logger()


def get_bm25_verdict(claim_text, retrieved_evidence, response_format_instructions):
    """Asks the LLM to verify the claim using the BM25 retrieved text."""
    prompt = f"""You are a strict fact-checking AI.
    Verify the following claim using ONLY the provided evidence. 

    {response_format_instructions}

    EVIDENCE:
    {retrieved_evidence}

    CLAIM: {claim_text}
    """

    client = ChatLlamaCppServer(
        model=model_alias,
        temperature=0.0,
        max_tokens=200,
    )

    messages = [HumanMessage(content=prompt)]
    response = client.invoke(messages)

    content = response.content
    tokens = (
        response.response_metadata.get("token_usage", {}).get("total_tokens", 0)
        if hasattr(response, "response_metadata")
        else 0
    )

    return content, tokens


def run_sparse_baseline():
    successful_runs = 0
    failed_runs = 0

    try:
        dataset_manager = DatasetManager()

        metadata = dataset_manager.get_experiment_metadata(environment="controlled")
        active_dataset = metadata["dataset_name"]
        use_meta = metadata["use_metadata"]

        response_format_instructions = get_dataset_response_format_instructions(
            active_dataset
        )

        logger.info(f"Starting Baseline (Sparse/BM25)...")
        logger.info(f"Environment: {metadata['environment']}")
        logger.info(f"Active Dataset: {active_dataset}")
        logger.info(f"Experiment Type: {metadata['experiment_type']}")
        logger.info(f"Using Metadata Super Query: {use_meta}")

        # The same evidence pool for every controlled system (see Evaluation/Utils/evidence.py)
        evidence_pools = EvidencePools(
            active_dataset, metadata["experiment_type"], use_meta
        )
        logger.info(f"Evidence pools: {evidence_pools.path} ({len(evidence_pools)} claims)")

        claims_data = dataset_manager.load_data()

        for line_number, data in enumerate(claims_data):
            claim_id = None
            claim_text = ""
            ground_truth = ""
            search_query = ""
            current_stage = "claim_setup"

            latency_retrieval = 0.0
            latency_generation = 0.0
            toks = 0

            raw_sources = []
            query_result = None

            try:
                claim_text = data.get("claim", "")
                ground_truth = data.get("label", "")

                search_query = claim_text
                if active_dataset == "AVERITEC" and use_meta:
                    search_query = dataset_manager.build_search_query(data)

                logger.info(f"[{line_number + 1}] Claim: {claim_text}")
                if search_query != claim_text:
                    logger.info(f"Enriched Search Query: {search_query}")

                claim_id = str(uuid.uuid4())

                Claim(
                    text=claim_text,
                    title="[Sparse] " + claim_text[:30] + "...",
                    claim_id=claim_id,
                )

                # --- THE RETRIEVAL STEP (BM25) ---
                current_stage = "retrieval"

                t0 = time.time()
                # --- Shared evidence pool: keep the BM25 top-N sentences ---
                pool_sentences = evidence_pools.sentences(data.get("internal_id"))

                if not pool_sentences:
                    save_no_evidence_result(
                        system_type="SparseRAG",
                        metadata=metadata,
                        data=data,
                        claim_id=claim_id,
                        claim_text=claim_text,
                        ground_truth=ground_truth,
                        use_meta=use_meta,
                    )
                    successful_runs += 1
                    continue

                top_sentences = bm25_top(search_query, pool_sentences, retrieval_top_n())
                formatted_results = [
                    {"title": f"{active_dataset} evidence (Rank {i + 1})", "snippet": sentence}
                    for i, sentence in enumerate(top_sentences)
                ]

                latency_retrieval = time.time() - t0

                combined_evidence = ""
                raw_sources = []

                for res in formatted_results:
                    combined_evidence += (
                        f"\n--- Source: {res['title']} ---\n{res['snippet']}...\n"
                    )
                    raw_sources.append(res)

                if not combined_evidence:
                    combined_evidence = (
                        f"No relevant evidence found in the {active_dataset} database."
                    )

                # --- THE GENERATION STEP ---
                current_stage = "generation"

                t0 = time.time()
                query_result, toks = get_bm25_verdict(
                    claim_text, combined_evidence, response_format_instructions
                )
                latency_generation = time.time() - t0

                if isinstance(query_result, list):
                    query_result = "\n".join(
                        (
                            item
                            if isinstance(item, str)
                            else (
                                str(item.get("text", item.get("content", "")))
                                if isinstance(item, dict)
                                else str(item)
                            )
                        )
                        for item in query_result
                    )
                elif not isinstance(query_result, str):
                    query_result = str(query_result)

                current_stage = "parsing"

                error_type = None
                error_message = None
                error_stage = None

                try:
                    if not query_result or not str(query_result).strip():
                        predicted_label = "Error"
                        error_type = "EmptyLLMResponse"
                        error_message = "The LLM returned an empty response."
                        error_stage = "parsing"
                        query_result = "The LLM failed to generate a response."

                    elif "VERDICT:" in query_result and "REASONING:" in query_result:
                        predicted_label = (
                            query_result.split("REASONING:")[0]
                            .replace("VERDICT:", "")
                            .strip()
                        )

                    else:
                        predicted_label = "Error"
                        error_type = "UnstructuredResponse"
                        error_message = "The LLM response did not contain both VERDICT and REASONING."
                        error_stage = "parsing"

                except Exception as e:
                    logger.exception(f"Error parsing verdict: {e}")
                    predicted_label = "Error"
                    error_type = type(e).__name__
                    error_message = str(e)
                    error_stage = "parsing"

                logger.info(f"BM25 Verdict: {predicted_label}")

                Answer(claim_id=claim_id, answer=query_result, graphs_folder=None)

                # --- LOG TO EXPERIMENTS DATABASE ---
                Experiment(
                    claim_id=claim_id,
                    dataset_claim_id=data.get("internal_id"),
                    predicted_label=predicted_label,
                    ground_truth=ground_truth,
                    latencies={
                        "preprocessor": 0.0,
                        "retrieval": latency_retrieval,
                        "generation": latency_generation,
                    },
                    tokens={"preprocessor": 0, "retrieval": 0, "generation": toks},
                    calls={"preprocessor": 0, "retrieval": 0, "generation": 1},
                    evidence_data={
                        "claim_text": claim_text,
                        "raw_sources": raw_sources,
                        "query_result": query_result,
                    },
                    system_type="SparseRAG",
                    environment=metadata["environment"],
                    dataset_name=metadata["dataset_name"],
                    experiment_type=metadata["experiment_type"],
                    use_metadata=use_meta,
                    error_details=(
                        f"Stage: {error_stage} | "
                        f"Type: {error_type} | "
                        f"Message: {error_message}"
                        if error_type is not None
                        else None
                    ),
                )

                if predicted_label == "Error":
                    failed_runs += 1
                else:
                    successful_runs += 1

                pause()

            except Exception as e:
                logger.exception(f"Error processing claim {line_number + 1}: {e}")

                try:
                    if claim_id is not None:
                        Experiment(
                            claim_id=claim_id,
                            dataset_claim_id=data.get("internal_id"),
                            predicted_label="Error",
                            ground_truth=ground_truth,
                            latencies={
                                "preprocessor": 0.0,
                                "retrieval": latency_retrieval,
                                "generation": latency_generation,
                            },
                            tokens={
                                "preprocessor": 0,
                                "retrieval": 0,
                                "generation": toks,
                            },
                            calls={
                                "preprocessor": 0,
                                "retrieval": 0,
                                "generation": 1 if query_result is not None else 0,
                            },
                            evidence_data={
                                "claim_text": claim_text,
                                "search_query": search_query,
                                "raw_sources": raw_sources,
                                "query_result": query_result,
                            },
                            system_type="SparseRAG",
                            environment=metadata["environment"],
                            dataset_name=metadata["dataset_name"],
                            experiment_type=metadata["experiment_type"],
                            use_metadata=use_meta,
                            error_details=(
                                f"Stage: {current_stage} | "
                                f"Type: {type(e).__name__} | "
                                f"Message: {str(e)}"
                            ),
                        )
                except Exception:
                    logger.exception(
                        f"Failed to save failed experiment for claim {line_number + 1}"
                    )

                failed_runs += 1
                continue

    except Exception as e:
        logger.exception(f"Fatal error during experiment: {e}")
    logger.info("=" * 20)
    logger.info("SPARSE BASELINE COMPLETE!")
    logger.info(f"Successfully processed: {successful_runs}")
    logger.info(f"Failed processing: {failed_runs}")
    logger.info("=" * 20)


if __name__ == "__main__":
    run_sparse_baseline()
