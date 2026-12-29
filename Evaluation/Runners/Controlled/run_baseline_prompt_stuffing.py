import os
import time
import uuid
import dotenv
from llamacpp_client import ChatLlamaCppServer, load_models, set_alias_map
from langchain_core.messages import HumanMessage
from log import Logger

from Evaluation.Utils.dataset_manager import DatasetManager
from Evaluation.Utils.evidence import EvidencePools
from Evaluation.Utils.run_helpers import pause, save_no_evidence_result
from Utils.prompt_manager import get_dataset_response_format_instructions
from Database.data_entities import Claim, Answer, Experiment

# Load environment variables
dotenv.load_dotenv("key.env", override=False)

model_alias = os.getenv("LLM_MODEL_ALIAS", "meta-llama-3")
model_port = int(os.getenv("LLM_MODEL_PORT", "8080"))

print(f"[Backend] Connecting to local llama.cpp server on port {model_port}...")
set_alias_map({model_alias: model_port})
load_models([model_alias])

# Configuration
USE_METADATA = os.getenv("AVERITEC_USE_METADATA") == "True"
logger = Logger("PromptStuffing-Controlled").get_logger()


def get_prompt_stuffing_verdict(
    claim_text, massive_evidence_string, response_format_instructions
):
    """Asks the LLM to verify the claim using the massive wall of retrieved text."""
    prompt = f"""You are a strict fact-checking AI.
    Verify the following claim using ONLY the provided evidence. 

    {response_format_instructions}

    EVIDENCE:
    {massive_evidence_string}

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
    if isinstance(content, list):
        content = "".join(
            item if isinstance(item, str) else item.get("text", "")
            for item in content
            if isinstance(item, (str, dict))
        )
    elif not isinstance(content, str):
        content = str(content)
    tokens = (
        response.response_metadata.get("token_usage", {}).get("total_tokens", 0)
        if hasattr(response, "response_metadata")
        else 0
    )

    return content, tokens


def run_prompt_stuffing_baseline_controlled():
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

        logger.info(f"Starting Baseline (Prompt Stuffing - Controlled)...")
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
            tokens_used = 0

            best_evidence = ""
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
                logger.info(f"Ground Truth: {ground_truth}")

                claim_id = str(uuid.uuid4())

                Claim(
                    text=claim_text,
                    title="[PromptStuff] " + claim_text[:30] + "...",
                    claim_id=claim_id,
                )

                # --- 1. Retrieval (Database Extract) ---
                current_stage = "retrieval"

                t0 = time.time()
                # --- Shared evidence pool: the whole pool goes into the prompt ---
                pool_sentences = evidence_pools.sentences(data.get("internal_id"))
                latency_retrieval = time.time() - t0

                if not pool_sentences:
                    save_no_evidence_result(
                        system_type="PromptStuffing",
                        metadata=metadata,
                        data=data,
                        claim_id=claim_id,
                        claim_text=claim_text,
                        ground_truth=ground_truth,
                        use_meta=use_meta,
                    )
                    successful_runs += 1
                    continue

                # The pool is ordered by relevance, so a cut drops the least relevant text.
                combined_evidence = "\n".join(pool_sentences)
                max_chars = int(os.getenv("PROMPT_STUFFING_MAX_CHARS", "20000"))
                if len(combined_evidence) > max_chars:
                    logger.warning(
                        f"Evidence is {len(combined_evidence)} chars: truncated to {max_chars}."
                    )
                    best_evidence = (
                        combined_evidence[:max_chars]
                        + "\n...[EVIDENCE TRUNCATED DUE TO CONTEXT LIMITS]..."
                    )
                else:
                    best_evidence = combined_evidence

                # --- 2. Generation (The LLM Call) ---
                current_stage = "generation"

                t0 = time.time()
                query_result, tokens_used = get_prompt_stuffing_verdict(
                    claim_text, best_evidence, response_format_instructions
                )
                latency_generation = time.time() - t0

                # --- 3. Verdict Parsing ---
                current_stage = "parsing"

                error_type = None
                error_message = None
                error_stage = None

                try:
                    if not query_result or not query_result.strip():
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

                logger.info(f"Prompt Stuffing Verdict: {predicted_label}")

                Answer(claim_id=claim_id, answer=query_result, graphs_folder=None)

                # --- 4. Log to DB ---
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
                    tokens={
                        "preprocessor": 0,
                        "retrieval": 0,
                        "generation": tokens_used,
                    },
                    calls={
                        "preprocessor": 0,
                        "retrieval": 0,
                        "generation": 1,
                    },
                    evidence_data={
                        "claim_text": claim_text,
                        "raw_sources": [],
                        "best_evidence": best_evidence,
                        "query_result": query_result,
                    },
                    system_type="PromptStuffing",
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
                                "generation": tokens_used,
                            },
                            calls={
                                "preprocessor": 0,
                                "retrieval": 0,
                                "generation": 1 if query_result is not None else 0,
                            },
                            evidence_data={
                                "claim_text": claim_text,
                                "search_query": search_query,
                                "raw_sources": [],
                                "best_evidence": best_evidence,
                                "query_result": query_result,
                            },
                            system_type="PromptStuffing",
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
    logger.info("PROMPT STUFFING (CONTROLLED) COMPLETE!")
    logger.info(f"Successfully processed: {successful_runs}")
    logger.info(f"Failed processing: {failed_runs}")
    logger.info("=" * 20)


if __name__ == "__main__":
    run_prompt_stuffing_baseline_controlled()
