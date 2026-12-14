"""Offline or consented Gemini chat from the terminal."""
import argparse
import json
from pathlib import Path
from dotenv import load_dotenv
from src.rag import RAGAssistant


def main():
    load_dotenv(); p=argparse.ArgumentParser(description='Chat with PDFs')
    p.add_argument('pdfs',nargs='*'); p.add_argument('--demo',action='store_true'); p.add_argument('--ocr',action='store_true'); p.add_argument('--mode',choices=['offline','gemini'],default='offline'); p.add_argument('--allow-ai-transfer',action='store_true'); p.add_argument('--top-k',type=int,choices=range(1,9),default=4); p.add_argument('--question'); p.add_argument('--summary',action='store_true')
    args=p.parse_args()
    files=[Path(x) for x in args.pdfs]
    if args.demo: files.insert(0,Path(__file__).resolve().parent/'sample_docs/sample_hr_policy.pdf')
    if not files: p.error('Provide a PDF or --demo.')
    try:
        a=RAGAssistant(mode=args.mode,allow_ai_transfer=args.allow_ai_transfer)
        for f in files: a.add_pdf(f,f.name,enable_ocr=args.ocr)
        if args.summary: print(json.dumps(a.summarise(),indent=2)); return
        if args.question: print(json.dumps(a.answer(args.question,top_k=args.top_k),indent=2)); return
        while True:
            try: q=input('Question (exit to quit): ').strip()
            except EOFError: break
            if q.lower() in ('exit','quit'): break
            if q: print(a.answer(q,top_k=args.top_k)['answer'])
    except (ValueError,OSError) as e: p.exit(1,f'Error: {e}\n')
if __name__=='__main__': main()
