"""Script handed to SageMaker ScriptProcessor steps. Runs one CLI subcommand from the project image."""
import sys

from driftguard_mlops.cli import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
