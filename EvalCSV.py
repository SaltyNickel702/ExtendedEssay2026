import argparse

parser = argparse.ArgumentParser(
	description="Analysis of generated Evaluation CSV"
)
parser.add_argument("--source","-s",type=str)

args = parser.parse_args()