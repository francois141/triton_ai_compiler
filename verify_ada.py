import sys

from utils.verify_ptx import verify_variants

if __name__ == "__main__":
    sys.exit(verify_variants("Ada", "sm_89"))
