"""Additional N=24 mechanism checks for the Oracle probe, opt-in GPU execution."""
import argparse,sys
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkout',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--execute',action='store_true');a=p.parse_args()
 if not a.execute:print('Plan only: N24 builder B1, attention/KV B1/B8');return
 from gpu_builder_validation import main as builder
 from gpu_attention_validation import main as attention
 a.output_dir.mkdir(parents=True,exist_ok=True)
 sys.argv=['gpu_builder_validation','--execute','--nodes','24','--batches','1','--output',str(a.output_dir/'builder24.json')];builder()
 sys.argv=['gpu_attention_validation','--execute','--nodes','24','--batches','1','8','--checkout',str(a.checkout),'--output',str(a.output_dir/'attention24.json')];attention()
 print('ORACLE_N24_CHECKS_PASS',flush=True)
if __name__=='__main__':main()
