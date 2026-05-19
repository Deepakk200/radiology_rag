"""
Verify project setup before running agents.
Run from project root: python scripts/verify_setup.py
"""
import os
import sys

# Ensure we run from project root (parent of scripts/)
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
os.chdir(_PROJECT_ROOT)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

PASS = "[PASS]"
FAIL = "[FAIL]"
MISSING = "[MISSING]"

results = []


def check_1_shared_data_format():
    """Import shared.data_format -all 4 classes loadable."""
    try:
        from shared.data_format import (
            VisualOutput,
            TextOutput,
            KnowledgeOutput,
            PipelineResult,
        )
        _ = VisualOutput, TextOutput, KnowledgeOutput, PipelineResult
        return PASS
    except Exception as e:
        return f"{FAIL} {e}"


def check_2_config():
    """Import config -no errors."""
    try:
        import config
        _ = config.DATA_DIR
        return PASS
    except Exception as e:
        return f"{FAIL} {e}"


def check_3_groq_api_key():
    """ .env file exists AND GROQ_API_KEY is set and not empty."""
    env_path = os.path.join(_PROJECT_ROOT, ".env")
    if not os.path.exists(env_path):
        return f"{FAIL} .env file not found"

    try:
        from dotenv import load_dotenv
        load_dotenv(env_path)
    except ImportError:
        # Fallback: manually parse .env
        with open(env_path, "r") as f:
            for line in f:
                line = line.strip()
                if line.startswith("GROQ_API_KEY="):
                    val = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        return PASS
                    return f"{FAIL} GROQ_API_KEY is empty"
        return f"{FAIL} GROQ_API_KEY not set"
    else:
        key = os.environ.get("GROQ_API_KEY")
        if key and key.strip():
            return PASS
        return f"{FAIL} GROQ_API_KEY not set or empty"


def check_4_images():
    """data/images/ folder exists -count and print .png file count."""
    from config import IMAGES_DIR

    if not os.path.isdir(IMAGES_DIR):
        return f"{MISSING} folder not found"

    count = sum(1 for f in os.listdir(IMAGES_DIR) if f.lower().endswith(".png"))
    return PASS, count


def check_5_indiana_reports():
    """data/indiana_reports.csv exists -print row count."""
    from config import INDIANA_REPORTS_CSV

    if not os.path.exists(INDIANA_REPORTS_CSV):
        return f"{MISSING} file not found"

    import pandas as pd
    df = pd.read_csv(INDIANA_REPORTS_CSV)
    return PASS, len(df)


def check_6_indiana_projections():
    """data/indiana_projections.csv exists -print row count."""
    from config import INDIANA_PROJ_CSV

    if not os.path.exists(INDIANA_PROJ_CSV):
        return f"{MISSING} file not found"

    import pandas as pd
    df = pd.read_csv(INDIANA_PROJ_CSV)
    return PASS, len(df)


def check_7_radlex():
    """data/radlex_terms.csv exists -print row count."""
    from config import RADLEX_CSV

    if not os.path.exists(RADLEX_CSV):
        return f"{MISSING} file not found"

    import pandas as pd
    df = pd.read_csv(RADLEX_CSV)
    return PASS, len(df)


def check_8_reports_csv():
    """data/reports.csv exists -if MISSING print run instruction."""
    from config import REPORTS_CSV

    if os.path.exists(REPORTS_CSV):
        import pandas as pd
        df = pd.read_csv(REPORTS_CSV)
        return PASS, len(df)
    return (MISSING, "Run: python scripts/prepare_indiana_data.py")


def check_9_packages():
    """All packages importable."""
    packages = [
        "torch",
        "faiss",
        "transformers",
        "sentence_transformers",
        "langchain",
        "langchain_groq",
        "groq",
        "PIL",
        "pandas",
        "numpy",
    ]
    missing = []
    for pkg in packages:
        try:
            if pkg == "PIL":
                __import__("PIL")
            else:
                __import__(pkg.replace("-", "_"))
        except ImportError:
            missing.append(pkg)
    if not missing:
        return PASS
    return f"{FAIL} cannot import: {', '.join(missing)}"


def main():
    critical_failed = False

    # Check 1
    r1 = check_1_shared_data_format()
    if r1 != PASS:
        critical_failed = True
    print(f"  CHECK 1  shared.data_format imports    {r1}")

    # Check 2
    r2 = check_2_config()
    if r2 != PASS:
        critical_failed = True
    print(f"  CHECK 2  config.py imports             {r2}")

    # Check 3
    r3 = check_3_groq_api_key()
    if r3 != PASS:
        critical_failed = True
    print(f"  CHECK 3  GROQ_API_KEY in .env          {r3}")

    # Check 4
    r4 = check_4_images()
    if isinstance(r4, tuple):
        status, count = r4
        print(f"  CHECK 4  data/images/ - {count} PNGs            {status}")
    else:
        print(f"  CHECK 4  data/images/               {r4}")

    # Check 5
    r5 = check_5_indiana_reports()
    if isinstance(r5, tuple):
        status, count = r5
        print(f"  CHECK 5  indiana_reports.csv - {count} rows   {status}")
    else:
        print(f"  CHECK 5  indiana_reports.csv        {r5}")

    # Check 6
    r6 = check_6_indiana_projections()
    if isinstance(r6, tuple):
        status, count = r6
        print(f"  CHECK 6  indiana_projections.csv - {count} rows {status}")
    else:
        print(f"  CHECK 6  indiana_projections.csv    {r6}")

    # Check 7
    r7 = check_7_radlex()
    if isinstance(r7, tuple):
        status, count = r7
        print(f"  CHECK 7  radlex_terms.csv - {count} rows   {status}")
    else:
        print(f"  CHECK 7  radlex_terms.csv           {r7}")

    # Check 8
    r8 = check_8_reports_csv()
    if isinstance(r8, tuple):
        if r8[0] == PASS:
            status, count = r8
            print(f"  CHECK 8  reports.csv - {count} rows        {status}")
        else:
            print(f"  CHECK 8  reports.csv                 {r8[0]}")
            print(f"           {r8[1]}")

    # Check 9
    r9 = check_9_packages()
    if r9 != PASS:
        critical_failed = True
    print(f"  CHECK 9  packages importable           {r9}")

    # Count passes
    def is_pass(r):
        if isinstance(r, tuple):
            return r[0] == PASS
        return r == PASS

    passed = sum(
        is_pass(r)
        for r in [r1, r2, r3, r4, r5, r6, r7, r8, r9]
    )

    print("  " + "-" * 50)
    if passed == 9:
        print("  Result: 9/9 checks passed. Ready to build indexes.")
        sys.exit(0)
    else:
        has_fail = any(FAIL in str(r) for r in [r1, r2, r3, r4, r5, r6, r7, r8, r9])
        msg = "Fix FAIL items" if has_fail else "Address MISSING items"
        print(f"  Result: {passed}/9 passed. {msg} before proceeding.")
        if critical_failed:
            sys.exit(1)
        sys.exit(0)


if __name__ == "__main__":
    main()
