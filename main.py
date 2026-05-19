"""
Main entry point for radiology RAG pipeline.

Supported inputs:
  --image  <path>   Chest X-ray image (PNG / JPEG)
  --report <text>   Raw radiology findings text

If non-medical text is provided via --report, the user is prompted
to re-enter valid medical text interactively (up to MAX_RETRIES attempts).

Examples:
  python main.py --image data/images/1000_IM-0003-1001.png
  python main.py --report "Bilateral infiltrates in lower lobes."
  python main.py --image data/images/scan.png --report "Cardiomegaly noted."
"""
import argparse
import os
import sys
import textwrap

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(_PROJECT_ROOT)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import config
from orchestrator.pipeline import Pipeline
from shared.image_validator import NonChestImageError
from shared.medical_validator import NonMedicalInputError, NonMedicalOutputError

MAX_RETRIES = 3   # how many times user can re-enter before we give up


# ─────────────────────────────────────────────────────────────────────────── #
#  Display helpers                                                             #
# ─────────────────────────────────────────────────────────────────────────── #

def _sep(char="=", width=52):
    print(char * width)


def _wrap(text: str, width: int = 68, indent: str = "  "):
    for line in textwrap.fill(text, width=width).splitlines():
        print(f"{indent}{line}")


def _print_not_chest_error(image_path: str, avg_score: float):
    filename = os.path.basename(image_path)
    _sep()
    print("  IMAGE TYPE ERROR")
    _sep()
    print()
    print(f"  File  : {filename}")
    print(f"  Score : {avg_score:.3f}  (chest X-ray threshold: 0.60)")
    print()
    print("  This system is designed exclusively for CHEST X-RAY analysis.")
    print("  The image you provided does not appear to be a chest X-ray.")
    print()
    print("  Common causes:")
    print("    - Brain MRI / CT scan")
    print("    - Abdominal or pelvic scan")
    print("    - Non-medical photograph")
    print("    - Lateral-only view without PA/AP chest projection")
    print()
    print("  Please provide a standard PA or AP chest radiograph and try again.")
    print()
    _sep()


def _print_non_medical_warning(attempt: int, retries_left: int, reason: str = ""):
    """
    Shown inline when input text is not medical.
    Non-fatal — user is prompted to try again.
    """
    print()
    _sep("─")
    print("  NON-MEDICAL CONTENT DETECTED")
    _sep("─")
    print()
    print("  This system only accepts radiology / chest X-ray content.")
    print()
    print("  Valid examples:")
    print('    - "Bilateral pleural effusion in lower lobes."')
    print('    - "No consolidation or pneumothorax identified."')
    print('    - "Cardiomegaly with mild pulmonary edema."')
    print()
    if reason:
        _wrap(f"Reason : {reason}", indent="  ")
        print()
    if retries_left > 0:
        print(f"  Please re-enter valid medical text. "
              f"({retries_left} attempt{'s' if retries_left > 1 else ''} remaining)")
    _sep("─")
    print()


def _print_non_medical_output_error(reason: str = ""):
    """Shown when the LLM generates a non-medical response — output suppressed."""
    _sep()
    print("  OUTPUT SUPPRESSED — NON-MEDICAL RESPONSE DETECTED")
    _sep()
    print()
    print("  The model generated a response that does not appear")
    print("  to be a valid radiology impression.")
    print("  Output has been suppressed for safety.")
    print()
    if reason:
        _wrap(f"Detail: {reason}", indent="  ")
        print()
    print("  Please try again with a valid chest X-ray image or")
    print("  radiology findings text.")
    print()
    _sep()


def _print_max_retries_exceeded():
    _sep()
    print("  TOO MANY INVALID ATTEMPTS")
    _sep()
    print()
    print(f"  You have entered non-medical text {MAX_RETRIES} times.")
    print()
    print("  This system is restricted to radiology report analysis only.")
    print("  Please restart and provide valid chest X-ray findings text.")
    print()
    _sep()


def _print_result(result):
    _sep()

    # ── Clinical Impression ──────────────────────────────────────────────── #
    impression = (
        result.structured_output.get("impression", "")
        if result.structured_output
        else result.summary or "No impression generated."
    )
    print("IMPRESSION:")
    print(impression)
    print()

    # ── Faithfulness ─────────────────────────────────────────────────────── #
    faith_label = "YES" if result.is_faithful else "NO"
    faith_score = (
        f"{result.faithfulness.combined_score:.3f}"
        if result.faithfulness
        else "N/A"
    )
    print(f"Faithful: {faith_label} (score: {faith_score})")

    # ── Entities / RadLex ────────────────────────────────────────────────── #
    if result.knowledge:
        entities_str = ", ".join(result.knowledge.extracted_entities[:5])
        concepts_str = ", ".join(result.knowledge.matched_concepts[:8])
        if entities_str:
            print(f"Entities extracted: {entities_str}")
        if concepts_str:
            print(f"RadLex concepts   : {concepts_str}")

    # ── Timing ───────────────────────────────────────────────────────────── #
    print(f"Time: {result.time_taken:.2f}s | RunID: {result.run_id[:8]}")

    _sep()

    # ── Plain-English Explanation ─────────────────────────────────────────── #
    plain = (
        result.structured_output.get("plain_english", "")
        if result.structured_output
        else ""
    )
    if plain:
        print()
        _sep("-")
        print("  WHAT THIS MEANS  (Plain English)")
        _sep("-")
        print()
        _wrap(plain, width=68, indent="  ")
        print()
        _sep("-")

    print()


# ─────────────────────────────────────────────────────────────────────────── #
#  Main                                                                        #
# ─────────────────────────────────────────────────────────────────────────── #

def main():
    parser = argparse.ArgumentParser(
        description="Radiology RAG pipeline — chest X-ray summarization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
        Examples:
          python main.py --image data/images/scan.png
          python main.py --report "Bilateral infiltrates in lower lobes."
          python main.py --image data/images/scan.png --report "Cardiomegaly noted."

        Only chest X-ray images and radiology report text are accepted.
        Non-medical text triggers a prompt to re-enter valid content.
        """),
    )
    parser.add_argument(
        "--image", type=str, default=None,
        help="Path to chest X-ray image (PNG or JPEG)",
    )
    parser.add_argument(
        "--report", type=str, default=None,
        help="Radiology findings text",
    )
    args = parser.parse_args()

    if not args.image and not args.report:
        parser.error("Provide --image and/or --report")

    # ── Resolve image path (image errors are always fatal — no retry) ─────── #
    image_path = None
    if args.image:
        image_path = args.image
        if not os.path.isabs(image_path):
            image_path = os.path.join(_PROJECT_ROOT, image_path)
        if not os.path.exists(image_path):
            print(f"Error: Image not found: {image_path}")
            sys.exit(1)

    # ── Build the pipeline once (expensive model loading) ────────────────── #
    pipe = Pipeline()

    # ── Resolve report text — with retry loop for non-medical input ───────── #
    report_text = args.report   # may be None if image-only mode

    attempt = 0
    while True:
        try:
            result = pipe.run(image_path=image_path, report_text=report_text)
            _print_result(result)
            break   # success — exit loop

        except NonMedicalInputError as e:
            attempt += 1
            retries_left = MAX_RETRIES - attempt
            _print_non_medical_warning(attempt, retries_left, reason=e.reason)

            if retries_left <= 0:
                _print_max_retries_exceeded()
                sys.exit(1)

            # Prompt user for new text interactively
            try:
                new_text = input("  Enter radiology report text: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n  Cancelled.")
                sys.exit(1)

            if not new_text:
                print("  No text entered. Please try again.")
                continue

            # Replace report_text with what the user just typed
            report_text = new_text

        except NonMedicalOutputError as e:
            # Output guard triggered — this is not retryable (bad evidence, not bad input)
            _print_non_medical_output_error(reason=e.reason)
            sys.exit(1)

        except NonChestImageError as e:
            # Image errors are always fatal — no retry makes sense
            _print_not_chest_error(image_path or "", e.avg_score)
            sys.exit(1)

        except Exception as e:
            print(f"\nPipeline error: {e}")
            raise


if __name__ == "__main__":
    main()