"""
Async orchestration pipeline - Agents 1+2+3 in parallel, MLflow tracking.
xxxx anonymization tokens from the IU dataset are cleaned before
Agent 3 entity extraction and before Agent 4 LLM summarization.
"""
import asyncio
import time
import uuid
import json
import os

import mlflow

import config
from shared.data_format import PipelineResult
from shared.image_validator import NonChestImageError
from shared.medical_validator import (
    validate_medical_input,
    validate_medical_output,
    NonMedicalInputError,
    NonMedicalOutputError,
)
from shared.text_cleaner import (
    clean_report_text,
    clean_entity_list,
    clean_findings_list,
)


class Pipeline:
    def __init__(self):
        try:
            from agent1_visual.visual_agent import VisualAgent
            self.a1 = VisualAgent()
            print("Agent 1 loaded.")
        except Exception as e:
            print(f"Agent 1 load failed: {e}")
            self.a1 = None

        try:
            from agent2_text.text_agent import TextAgent
            self.a2 = TextAgent()
            print("Agent 2 loaded.")
        except Exception as e:
            print(f"Agent 2 load failed: {e}")
            self.a2 = None

        try:
            from agent3_knowledge.knowledge_agent import KnowledgeAgent
            self.a3 = KnowledgeAgent()
            print("Agent 3 loaded.")
        except Exception as e:
            print(f"Agent 3 load failed: {e}")
            self.a3 = None

        try:
            from agent4_summarize.summarize_agent import SummarizeAgent
            self.a4 = SummarizeAgent()
            print("Agent 4 loaded.")
        except Exception as e:
            print(f"Agent 4 load failed: {e}")
            self.a4 = None

        mlflow.set_tracking_uri(config.MLFLOW_DIR)
        mlflow.set_experiment("radiology_rag_research")
        print(f"MLflow tracking at: {config.MLFLOW_DIR}")
        print("All agents loaded. Async pipeline ready.")

    async def _run_agent1(self, image_path):
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.a1.run, image_path)

    async def _run_agent2(self, report_text, fallback_reports):
        loop = asyncio.get_event_loop()
        if report_text:
            return await loop.run_in_executor(
                None, lambda: self.a2.run(report_text=report_text)
            )
        else:
            return await loop.run_in_executor(
                None, lambda: self.a2.run(fallback_reports=fallback_reports)
            )

    async def _run_agents_parallel(self, image_path, report_text):
        tasks = []
        if image_path and self.a1:
            tasks.append(self._run_agent1(image_path))
        if report_text and self.a2:
            tasks.append(self._run_agent2(report_text, None))

        if not tasks:
            return None, None

        results = await asyncio.gather(*tasks, return_exceptions=True)
        v = results[0] if image_path and self.a1 else None
        t_idx = 1 if (image_path and self.a1 and report_text and self.a2) else 0
        t = results[t_idx] if report_text and self.a2 else None

        # Re-raise NonChestImageError — never swallow it
        if isinstance(v, NonChestImageError):
            raise v
        if isinstance(v, Exception):
            print(f"Agent 1 failed: {v}")
            v = None

        if isinstance(t, Exception):
            raise RuntimeError(f"Agent 2 failed: {t}")

        # Image-only mode: feed Agent 1 results into Agent 2 as fallback
        if not report_text and v and self.a2:
            t = await self._run_agent2(None, v.retrieved_reports)
            if isinstance(t, Exception):
                raise RuntimeError(f"Agent 2 (fallback) failed: {t}")

        return v, t

    def run(self, image_path=None, report_text=None) -> PipelineResult:
        self.last_stage = "data_loading"
        if not image_path and not report_text:
            raise ValueError("Need image_path or report_text")

        # ── LAYER 1: Input guard ──────────────────────────────────────────── #
        self.last_stage = "input_validation"
        if report_text:
            validate_medical_input(report_text)

        run_id = str(uuid.uuid4())[:8]
        t_start = time.time()
        agent_times = {}

        mlflow.end_run()
        with mlflow.start_run(run_name=f"run_{run_id}"):
            mlflow.log_param("run_id", run_id)
            mlflow.log_param("has_image", bool(image_path))
            mlflow.log_param("has_report", bool(report_text))
            mlflow.log_param("agent1_model", getattr(config, "BIOVIL_MODEL", "N/A"))
            mlflow.log_param("agent2_model", config.TEXT_MODEL)
            mlflow.log_param("agent4_model", config.GROQ_MODEL_PRIMARY)

            self.last_stage = "retrieval"
            t1 = time.time()
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            v, t = loop.run_until_complete(
                self._run_agents_parallel(image_path, report_text)
            )
            loop.close()
            agent_times["agents_1_2_parallel"] = round(time.time() - t1, 2)

            # ── Collect and CLEAN findings before Agent 3 ─────────────────── #
            # The IU dataset anonymizes PHI with 'xxxx'. Clean it here so
            # Agent 3 never extracts "pulmonary xxxx" as an entity.
            self.last_stage = "knowledge"
            t3 = time.time()
            raw_findings = []
            if v:
                raw_findings.extend(v.findings)
            if t:
                raw_findings.extend(t.key_findings)

            # Deduplicate (order-preserving: set() order is per-process random)
            # then clean xxxx tokens from every finding string
            all_findings = clean_findings_list(list(dict.fromkeys(raw_findings)))

            k = self.a3.run(all_findings) if self.a3 else None

            # ── Clean entities returned by Agent 3 ───────────────────────── #
            # Even after cleaning input findings, scispaCy may still extract
            # partial xxxx fragments. Clean the entity list too.
            if k and hasattr(k, 'extracted_entities'):
                k.extracted_entities = clean_entity_list(k.extracted_entities)

            agent_times["agent3"] = round(time.time() - t3, 2)

            self.last_stage = "generation"
            t4 = time.time()
            structured, faith = self.a4.run(v, t, k) if self.a4 else (None, None)
            agent_times["agent4"] = round(time.time() - t4, 2)

            total = round(time.time() - t_start, 2)
            summary = (
                structured.get("impression", "") if structured else "GENERATION_FAILED"
            )

            # ── LAYER 2: Output guard ─────────────────────────────────────── #
            self.last_stage = "output_validation"
            if summary and summary != "GENERATION_FAILED":
                validate_medical_output(summary)

            self.last_stage = "logging"
            if faith:
                mlflow.log_metric("faithfulness_support_rate", faith.support_rate)
                mlflow.log_metric("contradiction_rate", faith.contradiction_rate)
                mlflow.log_metric("evidence_similarity", faith.evidence_similarity)
            mlflow.log_metric("total_time_sec", total)
            mlflow.log_metric("num_entities", len(k.extracted_entities) if k else 0)

            result = PipelineResult(
                summary=summary,
                structured_output=structured,
                faithfulness=faith,
                is_faithful=faith.is_faithful if faith else False,
                visual=v,
                text=t,
                knowledge=k,
                run_id=run_id,
                time_taken=total,
                agent_times=agent_times,
                model_versions={
                    "agent1": getattr(config, "BIOVIL_MODEL", "N/A"),
                    "agent2": config.TEXT_MODEL,
                    "agent4": config.GROQ_MODEL_PRIMARY,
                },
            )

            os.makedirs("evaluation/results", exist_ok=True)
            out_path = f"evaluation/results/run_{run_id}.json"
            with open(out_path, "w") as f:
                json.dump(result.to_dict(), f, indent=2, default=str)
            mlflow.log_artifact(out_path)

            self.last_stage = "done"
            return result