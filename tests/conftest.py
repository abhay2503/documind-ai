import sys
from pathlib import Path

# The worker modules live in the project root (no package), like Lambda's task root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
