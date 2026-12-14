"""Local Streamlit PDF assistant. All document content is rendered as plain text."""
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
from src.rag import RAGAssistant
from src.pdf_loader import MAX_BYTES

load_dotenv()
BASE=Path(__file__).resolve().parent
st.set_page_config(page_title='AI PDF Chat Assistant',page_icon='📄',layout='wide')
st.title('AI PDF Chat Assistant')
st.caption('Fasal Rahman P • Local RAG portfolio • Document evidence, not professional advice')
with st.sidebar:
    mode=st.radio('Retrieval mode',['offline','gemini'])
    consent=st.checkbox('Authorize sending document text and questions to Gemini') if mode=='gemini' else False
    ocr=st.checkbox('OCR scanned pages (Tesseract required)',value=True)
    top_k=st.slider('Retrieved excerpts',1,8,4)
    chunk_size=st.select_slider('Chunk size',[500,800,1000,1500],value=1000)
    files=st.file_uploader('PDF documents (up to 10)',type='pdf',accept_multiple_files=True)
    use_demo=st.checkbox('Include fictional HR policy',value=True)
    if st.button('Build new index',type='primary',disabled=(mode=='gemini' and not consent) or not (files or use_demo)):
        st.session_state.pop('assistant',None); st.session_state.messages=[]
        try:
            assistant=RAGAssistant(mode=mode,allow_ai_transfer=consent)
            if len(files)>10 or any(f.size>MAX_BYTES for f in files):
                raise ValueError('Upload up to 10 PDFs, each at most 10 MB.')
            if use_demo:
                assistant.add_pdf(BASE/'sample_docs/sample_hr_policy.pdf','sample_hr_policy.pdf',chunk_size,ocr)
            for f in files:
                assistant.add_pdf(f,f.name,chunk_size,ocr)
            st.session_state.assistant=assistant
            st.success(f'Indexed {len(assistant.documents)} unique PDFs, {len(assistant.store)} chunks.')
        except ValueError as e: st.error(str(e))
        except Exception: st.error('Indexing failed. Check PDF, OCR and provider settings.')
    if st.button('Reset documents and chat'):
        st.session_state.pop('assistant',None); st.session_state.messages=[]; st.rerun()
    if st.button('Clear chat'):
        st.session_state.messages=[]; st.rerun()
assistant=st.session_state.get('assistant')
messages=st.session_state.setdefault('messages',[])
# Switching away from Gemini or withdrawing consent disables the existing index until rebuilt.
ready=bool(assistant and len(assistant.store) and assistant.mode==mode and (mode=='offline' or consent))
if not ready:
    st.info('Build an index in the sidebar. Offline mode uses local TF-IDF and quoted excerpts.')
else:
    st.caption(f'Active index: {assistant.mode} | {len(assistant.documents)} unique PDFs | {len(assistant.store)} chunks')
    if st.button('Extractive summary'):
        messages.append({'role':'assistant','result':assistant.summarise()})
for msg in messages:
    with st.chat_message(msg['role']):
        if msg['role']=='user': st.text(msg['text'])
        else:
            r=msg['result']; st.text(r['answer'])
            if r['sources']:
                with st.expander('Verified source excerpts'):
                    for s in r['sources']:
                        st.text(s['label']+(' — OCR: verify original' if s['ocr'] else '')); st.text(s['text'])
                        if s['score'] is not None: st.caption(f'Retrieval similarity: {s["score"]:.3f} (not confidence)')
question=st.chat_input('Ask a self-contained question',disabled=not ready,max_chars=1000)
if question and ready:
    messages.append({'role':'user','text':question})
    try:
        r=assistant.answer(question,top_k=top_k)
    except ValueError as e: r={'answer':str(e),'sources':[]}
    except Exception: r={'answer':'Retrieval failed. Check local configuration.','sources':[]}
    messages.append({'role':'assistant','result':r})
    st.session_state.messages=messages[-40:]; st.rerun()
