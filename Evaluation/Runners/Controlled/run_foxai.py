import os
import time
import uuid
import dotenv
from llamacpp_client import load_models, set_alias_map
from log import Logger

from Evaluation.Utils.dataset_manager import DatasetManager
from Evaluation.Utils.evidence import EvidencePools
from Evaluation.Utils.run_helpers import pause, save_no_evidence_result
from Utils.prompt_manager import get_dataset_response_format_instructions
from Preprocessor.preprocessing_pipeline import Preprocessing_Pipeline
from GraphRAG.rag_pipeline import RAG_Pipeline
from Database.data_entities import Claim, Answer, Experiment

dotenv.load_dotenv("key.env", override=False)

model_alias = os.getenv("LLM_MODEL_ALIAS", "meta-llama-3")
model_port = int(os.getenv("LLM_MODEL_PORT", "8080"))

print(f"[Backend] Connecting to local llama.cpp server on port {model_port}...")
set_alias_map({model_alias: model_port})
load_models([model_alias])

logger = Logger("Fox-AI-Controlled").get_logger()


def run_controlled_experiment():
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

        logger.info(f"Starting Controlled Experiment (FoxAI)...")
        logger.info(f"Environment: {metadata['environment']}")
        logger.info(f"Active Dataset: {active_dataset}")
        logger.info(f"Experiment Type: {metadata['experiment_type']}")
        logger.info(f"Using Metadata Super Query: {use_meta}")

        # The same evidence pool for every controlled system (see Evaluation/Utils/evidence.py)
        evidence_pools = EvidencePools(
            active_dataset, metadata["experiment_type"], use_meta
        )
        logger.info(f"Evidence pools: {evidence_pools.path} ({len(evidence_pools)} claims)")

        preprocessor = Preprocessing_Pipeline()
        rag = RAG_Pipeline()

        claims_data = dataset_manager.load_data()

        for line_number, data in enumerate(claims_data):
            claim = None
            claim_id = None
            claim_text = ""
            ground_truth = ""
            search_query = ""
            current_stage = "claim_setup"

            latencies = {}
            tokens = {}
            calls = {}

            mock_srcs = []
            query_result = None

            try:
                claim_text = data.get("claim", "")
                ground_truth = data.get("label", "")

                search_query = claim_text
                if active_dataset == "AVERITEC" and use_meta:
                    search_query = dataset_manager.build_search_query(data)

                nei_label = (
                    "NOT ENOUGH INFO"
                    if active_dataset == "FEVER"
                    else "Not Enough Evidence"
                )

                logger.info(f"[{line_number + 1}] Claim: {claim_text}")
                if search_query != claim_text:
                    logger.info(f"Enriched Search Query: {search_query}")
                logger.info(f"Ground Truth: {ground_truth}")

                current_stage = "evidence_retrieval"

                # --- Shared evidence pool ---
                pool_sentences = evidence_pools.sentences(data.get("internal_id"))
                perfect_evidence = " ".join(pool_sentences)

                if not perfect_evidence and ground_truth != nei_label:
                    logger.warning(
                        "Could not find evidence in knowledge base for this claim."
                    )

                logger.info(f"Perfect Evidence Retrieved: {perfect_evidence[:100]}...")

                # --- THE SHORT-CIRCUIT ---
                if not perfect_evidence:
                    logger.info(
                        f"No evidence available. Short-circuiting to {nei_label}."
                    )
                    claim_id = str(uuid.uuid4())

                    Claim(
                        text=claim_text,
                        title="[NEI] " + claim_text[:30] + "...",
                        claim_id=claim_id,
                    )
                    save_no_evidence_result(
                        system_type="FoxAI-GraphRAG",
                        metadata=metadata,
                        data=data,
                        claim_id=claim_id,
                        claim_text=claim_text,
                        ground_truth=ground_truth,
                        use_meta=use_meta,
                    )
                    successful_runs += 1
                    continue

                # --- NORMAL PIPELINE ---
                claim_id = str(uuid.uuid4())

                current_stage = "preprocessing"

                # 1. Preprocessing
                t0 = time.time()
                claim_title, prep_claim_metrics = preprocessor.run_claim_pipe(
                    claim_text
                )

                if not claim_title:
                    raise RuntimeError("Claim preprocessing returned an empty title.")

                latencies["preprocessor"] = time.time() - t0
                tokens["preprocessor"] = prep_claim_metrics.get("total", 0)
                calls["preprocessor"] = prep_claim_metrics.get("calls", 0)

                claim = Claim(claim_text, claim_title, claim_id=claim_id)

                current_stage = "retrieval"

                # 2. Retrieval (Mock Scraper)
                t0 = time.time()
                mock_srcs = [
                    {
                        "title": f"{active_dataset} Perfect Evidence",
                        "url": "Local_DB",
                        "site": "Dataset",
                        "body": perfect_evidence,
                    }
                ]
                preprocessed_sources, prep_metrics = preprocessor.run_sources_pipe(
                    mock_srcs
                )
                latencies["retrieval"] = time.time() - t0
                tokens["retrieval"] = prep_metrics.get("total", 0)
                calls["retrieval"] = prep_metrics.get("calls", 0)

                claim.add_sources(preprocessed_sources)

                # Safety Check: Entities
                has_entities = False
                for src in preprocessed_sources:
                    entities = src.get("entities")
                    if entities is not None and entities != "[]" and len(entities) > 0:
                        has_entities = True
                        break

                if not has_entities:
                    logger.info(
                        "NER extracted 0 entities. Short-circuiting to prevent Neo4j crash."
                    )
                    predicted_label = "Error"
                    query_result = f"VERDICT: {nei_label}\nREASONING: Evidence was provided, but the NER model failed to extract any entities to build a graph."
                    Answer(claim_id=claim.id, answer=query_result, graphs_folder=None)

                    Experiment(
                        claim_id=claim_id,
                        dataset_claim_id=data.get("internal_id"),
                        predicted_label=predicted_label,
                        ground_truth=ground_truth,
                        latencies=latencies,
                        tokens=tokens,
                        calls=calls,
                        evidence_data={
                            "claim_text": claim_text,
                            "raw_sources": mock_srcs,
                            "query_result": query_result,
                        },
                        system_type="FoxAI-GraphRAG",
                        environment=metadata["environment"],
                        dataset_name=metadata["dataset_name"],
                        experiment_type=metadata["experiment_type"],
                        use_metadata=use_meta,
                        error_details=(
                            "Stage: retrieval | "
                            "Type: NoEntities | "
                            "Message: NER extracted 0 entities."
                        ),
                    )
                    failed_runs += 1
                    continue

                current_stage = "generation"

                # 3. GraphRAG Generation
                t0 = time.time()
                query_result, graphs_folder, t_usage = rag.run_pipeline(
                    preprocessed_sources,
                    claim.text,
                    claim.id,
                    response_format_instructions,
                )
                latencies["generation"] = time.time() - t0
                tokens["generation"] = t_usage.get("llm_total", t_usage.get("total", 0))
                calls["generation"] = t_usage.get("llm_calls", t_usage.get("calls", 0))

                current_stage = "parsing"

                error_type = None
                error_message = None
                error_stage = None

                # 4. Verdict Parsing
                try:
                    if isinstance(query_result, list):
                        query_result = "\n".join(
                            item if isinstance(item, str) else str(item)
                            for item in query_result
                        )
                    elif query_result is not None and not isinstance(query_result, str):
                        query_result = str(query_result)

                    if not query_result or not query_result.strip():
                        predicted_label = "Error"
                        query_result = "The LLM failed to generate a response."

                        error_type = "EmptyLLMResponse"
                        error_message = "The LLM returned an empty response."
                        error_stage = current_stage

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
                        error_stage = current_stage

                except Exception as e:
                    logger.exception(f"Error parsing verdict: {e}")
                    predicted_label = "Error"

                    error_type = type(e).__name__
                    error_message = str(e)
                    error_stage = current_stage

                logger.info(f"FoxAI Verdict: {predicted_label}")

                Answer(
                    claim_id=claim.id, answer=query_result, graphs_folder=graphs_folder
                )

                # 5. Log Experiment Metrics
                Experiment(
                    claim_id=claim_id,
                    dataset_claim_id=data.get("internal_id"),
                    predicted_label=predicted_label,
                    ground_truth=ground_truth,
                    latencies=latencies,
                    tokens=tokens,
                    calls=calls,
                    evidence_data={
                        "claim_text": claim_text,
                        "raw_sources": mock_srcs,
                        "query_result": query_result,
                    },
                    system_type="FoxAI-GraphRAG",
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
                    Experiment(
                        claim_id=claim.id if claim is not None else None,
                        dataset_claim_id=data.get("internal_id"),
                        predicted_label="Error",
                        ground_truth=ground_truth,
                        latencies=latencies,
                        tokens=tokens,
                        calls=calls,
                        evidence_data={
                            "claim_text": claim_text,
                            "search_query": search_query,
                            "raw_sources": mock_srcs,
                            "query_result": query_result,
                        },
                        system_type="FoxAI-GraphRAG",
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

                except Exception as experiment_error:
                    logger.exception(
                        f"Failed to save failed experiment for claim "
                        f"{line_number + 1}: {experiment_error}"
                    )

                failed_runs += 1
                continue

    except FileNotFoundError as e:
        logger.exception(f"Could not find dataset files. {e}")
    except Exception as e:
        logger.exception(f"Fatal error during controlled experiment: {e}")
    logger.info("=" * 20)
    logger.info("CONTROLLED EXPERIMENT COMPLETE!")
    logger.info(f"Successfully processed: {successful_runs}")
    logger.info(f"Failed processing: {failed_runs}")
    logger.info("=" * 20)


if __name__ == "__main__":
    run_controlled_experiment()
