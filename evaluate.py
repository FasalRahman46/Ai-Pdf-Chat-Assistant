"""Small reproducible retrieval smoke evaluation using the original fictional HR PDF."""
import json
from pathlib import Path
from src.rag import RAGAssistant, ABSTAIN
BASE=Path(__file__).resolve().parent
CASES=[('How many days of annual leave do employees receive?','30 calendar days',2),('What is the probation period for new employees?','six-month probation',1),('How many days can employees work from home per week?','two days per week',3),('When must business travel expenses be submitted?','within 30 days',3),('What are standard working hours?','9:00 AM to 6:00 PM',1),('What is the molecular weight of benzene?',None,None)]

def run():
    a=RAGAssistant(); p=BASE/'sample_docs/sample_hr_policy.pdf'; a.add_pdf(p,p.name)
    results=[]
    for q,phrase,page in CASES:
        r=a.answer(q)
        passed=any(phrase in s['text'] and s['label'].endswith(f'page {page}') for s in r['sources']) if phrase else r['answer']==ABSTAIN and not r['sources']
        results.append({'question':q,'expected_phrase':phrase,'expected_page':page,'passed':passed,'sources':r['sources']})
    return {'evaluated':len(results),'passed':sum(r['passed'] for r in results),'results':results,'scope':'Small synthetic HR policy smoke evaluation; not a general accuracy benchmark.'}

if __name__=='__main__':
    report=run(); path=BASE/'outputs/evaluation.json'; path.parent.mkdir(exist_ok=True); path.write_text(json.dumps(report,indent=2)+'\n'); print(f"{report['passed']}/{report['evaluated']} evaluation cases passed"); raise SystemExit(0 if report['passed']==report['evaluated'] else 1)
