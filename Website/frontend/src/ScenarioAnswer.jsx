import React, {useEffect, useRef, useState} from 'react';
import {Link} from 'react-router-dom';
import {BookOpen, RotateCcw, Sparkles} from 'lucide-react';
import {apiFetch} from './api.js';
import {parseCitedLine} from './citationParts.js';

function CitedText({text,sources}) {
  const render=line=>parseCitedLine(line).map((token,i)=>{
    if(token.type==='strong')return <strong key={i}>{token.text}</strong>;
    if(token.type==='citations'){
      return <React.Fragment key={i}>{token.ids.map((id,idx)=>{
        const p=sources.find(s=>s.citation===id);
        const sep=idx<token.ids.length-1?' ':'';
        return p?<React.Fragment key={`${id}-${idx}`}><Link className="answer-citation" to={`/case/${p.document_id}?page=${p.page_number}&passage=${encodeURIComponent(p.passage_id)}`} title={`${p.document.title}, PDF page ${p.page_number}`}>[{id}]</Link>{sep}</React.Fragment>:<React.Fragment key={`${id}-${idx}`}>[{id}]{sep}</React.Fragment>;
      })}</React.Fragment>;
    }
    return token.text;
  });
  return <div className="answer-prose">{text.replace(/^\[OUT_OF_SCOPE\]\s*/,'').split('\n').filter(Boolean).map((line,i)=>/^#{1,3}\s/.test(line)?<h3 key={i}>{render(line.replace(/^#{1,3}\s*/,''))}</h3>:<p key={i}>{render(line)}</p>)}</div>;
}
export default function ScenarioAnswer({question,category='',from='',to='',automatic=false,privatePreview=false}) {
  const key=JSON.stringify([question,category,from,to]);
  const [answer,setAnswer]=useState(''),[sources,setSources]=useState([]),[status,setStatus]=useState('idle'),[error,setError]=useState(''),[reused,setReused]=useState(false);
  const controller=useRef(null);
  const run=async()=>{
    controller.current?.abort();const abort=new AbortController();controller.current=abort;
    setStatus('working');setError('');setReused(false);setAnswer('');setSources([]);
    try {
      const response=await apiFetch('/api/answer',{method:'POST',headers:{'content-type':'application/json'},signal:abort.signal,
        body:JSON.stringify({question,...(category?{category}:{}),...(from?{date_from:from}:{}),...(to?{date_to:to}:{})})});
      if(!response.ok){let data;try{data=await response.json();}catch{}throw new Error(data?.detail||`Answer service failed (${response.status})`);}
      const reader=response.body.getReader(),decoder=new TextDecoder();let buffer='',text='',evidence=[],completed=false;
      while(true){const {value,done}=await reader.read();buffer+=decoder.decode(value||new Uint8Array(),{stream:!done});
        const lines=buffer.split('\n');buffer=lines.pop()||'';
        for(const line of lines){if(!line.trim())continue;const event=JSON.parse(line);
          if(event.type==='cache')setReused(true);
          if(event.type==='sources'){evidence=event.sources;setSources(evidence);}
          if(event.type==='token'){text+=event.text;setAnswer(text);}
          if(event.type==='error')throw new Error(event.message);
          if(event.type==='done'){
            if((!event.citation_check.identifiers_valid||event.citation_check.section_numbers_anchored===false)&&!event.outside_collection&&!event.insufficient_evidence){setAnswer('');throw new Error('The draft failed its citation or section-number checks and has been withheld. Review the evidence below or retry.');}
            completed=true;if(event.citation_check.uncited_legal_paragraphs?.length&&!event.outside_collection&&!event.insufficient_evidence)setError('Some statements may lack source citations. Treat this as a draft and check the original passages.');setStatus('done');
          }
        }
        if(done)break;
      }
      if(!completed)throw new Error('Generation stopped before the draft completed. Please retry.');
    }catch(e){if(e.name!=='AbortError'&&controller.current===abort){setAnswer('');setError(e.message);setStatus('error');}}
  };
  useEffect(()=>{
    // The backend cache includes the source, model and prompt identities. A
    // question-only browser cache could restore a draft from a previous model.
    setError('');setReused(false);setAnswer('');setSources([]);setStatus('idle');if(automatic)run();
    return()=>controller.current?.abort();
  },[key,automatic]);
  return <section className="answer-panel" aria-label="AI scenario explanation"><div className="answer-heading"><div><p className="eyebrow">{privatePreview?'QWEN 4B · PRIVATE PREVIEW':'LOCAL QWEN + RETRIEVED EVIDENCE'}</p><h2><Sparkles size={20}/>{privatePreview?'Cited research draft':'An explanation for your scenario'}</h2></div>{status!=='working'&&<button type="button" className="btn secondary" onClick={run}>{status==='idle'?<Sparkles size={16}/>:<RotateCcw size={16}/>} {status==='idle'?(privatePreview?'Generate cited draft':'Generate explanation'):'Draft again'}</button>}</div>
    <p className="answer-notice">{privatePreview?'AI-generated research draft. Open the linked source pages to check the quotations, dates and context.':'AI-generated research draft. Check the linked passages and their dates. A citation link does not establish that the interpretation is correct or that a case applies to you.'}</p>
    {reused&&<p className="answer-status">Showing a previous local draft for this question and source excerpts.</p>}{status==='idle'&&<p>The local language model can explain relevant provisions, compare retrieved decisions, and identify missing facts. It uses the selected collection as evidence.</p>}
    {status==='working'&&<p className="answer-status" role="status"><span className="spinner"/> {answer?'Writing an unverified draft…':'Reading sources, drafting comparisons and checking quotations… This CPU may take a few minutes.'}</p>}
    {error&&<div className="answer-error" role="alert">{error}</div>}
    {answer&&<CitedText text={answer} sources={sources}/>}
    {sources.length>0&&<details className="answer-sources"><summary>Inspect the {sources.length} source excerpts supplied to Qwen</summary>{sources.map(source=><article key={source.citation}><h3><Link to={`/case/${source.document_id}?page=${source.page_number}&passage=${encodeURIComponent(source.passage_id)}`}>[{source.citation}] {source.document.title}</Link></h3><p>PDF page {source.page_number}{source.section_number?` · Section ${source.section_number}`:''} · {source.document.date||'Date not recorded'} · {source.document.version_note||source.purpose}</p><blockquote>{source.context_excerpt}</blockquote><Link className="btn text-btn" to={`/case/${source.document_id}?page=${source.page_number}&passage=${encodeURIComponent(source.passage_id)}`}><BookOpen size={16}/>Read original context</Link></article>)}</details>}
  </section>;
}
