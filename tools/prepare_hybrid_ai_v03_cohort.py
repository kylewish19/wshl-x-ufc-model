"""Prepare registered April 2026 cohort with unchanged chronological reconstruction."""
import prepare_hybrid_ai_v01_diagnostic as original
if __name__=="__main__":
    original.TEST_START="2026-04-01"
    original.TEST_END="2026-05-01"
    original.main()
