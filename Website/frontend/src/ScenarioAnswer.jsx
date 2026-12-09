import React, {useEffect, useRef, useState} from 'react';
import {Link} from 'react-router-dom';
import {BookOpen, FileText, RotateCcw, Sparkles} from 'lucide-react';
import {apiFetch, apiURL} from './api.js';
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

  const blocks=[];
  let listItems=[];
  const flushList=()=>{
    if(listItems.length){
      blocks.push(<ul key={`ul-${blocks.length}`}>{listItems.map((item,idx)=><li key={idx}>{render(item)}</li>)}</ul>);
      listItems=[];
    }
  };
  for(const rawLine of text.replace(/^\[OUT_OF_SCOPE\]\s*/,'').split('\n')){
    const line=rawLine.trim();
    if(!line){flushList();continue;}
    if(/^[-*•]\s+/.test(line)){
      listItems.push(line.replace(/^[-*•]\s+/,''));
      continue;
    }
    flushList();
    if(/^#{1,3}\s/.test(line)){
      blocks.push(<h3 key={`h-${blocks.length}`}>{render(line.replace(/^#{1,3}\s*/,''))}</h3>);
    }else{
      blocks.push(<p key={`p-${blocks.length}`}>{render(line)}</p>);
    }
  }
  flushList();
  return <div className="answer-prose">{blocks}</div>;
}

function SourceEvidenceCard({source}) {
  const quotes=Array.isArray(source.selected_quotes)&&source.selected_quotes.length
    ? source.selected_quotes
    : [source.context_excerpt];
  const readerUrl=`/case/${source.document_id}?page=${source.page_number}&passage=${encodeURIComponent(source.passage_id)}`;
  const pdfUrl=`${apiURL(`/api/documents/${encodeURIComponent(source.document_id)}/pdf`)}#page=${source.page_number}`;
  return <article className="answer-source-card">
    <div className="answer-source-head">
      <span className="answer-source-badge">{source.citation}</span>
      <div>
        <h4><Link to={readerUrl}>{source.document.title}</Link></h4>
        <p className="answer-source-meta">
          PDF page {source.page_number}
          {source.section_number?` · Section ${source.section_number}`:''}
          {source.document.date?` · ${source.document.date}`:''}
          {source.selected_role?` · ${source.selected_role}`:''}
        </p>
      </div>
    </div>
    {quotes.map((quote,idx)=><blockquote key={idx}>{quote}</blockquote>)}
    <div className="answer-source-actions">
      <Link className="btn text-btn" to={readerUrl}><BookOpen size={15}/>Read highlighted page</Link>
      <a className="btn text-btn" href={pdfUrl} target="_blank" rel="noopener noreferrer"><FileText size={15}/>Open original PDF</a>
    </div>
  </article>;
}

export default function ScenarioAnswer({question,category='',from='',to='',automatic=false,privatePreview=false}) {
  const key=JSON.stringify([question,category,from,to]);
  const [answer,setAnswer]=useState(''),[sources,setSources]=useState([]),[citedIds,setCitedIds]=useState([]),[status,setStatus]=useState('idle'),[stageMessage,setStageMessage]=useState(''),[error,setError]=useState(''),[reused,setReused]=useState(false);
  const controller=useRef(null);
  const run=async()=>{
    controller.current?.abort();const abort=new AbortController();controller.current=abort;
    setStatus('working');setStageMessage('Retrieving relevant judgments and statutes…');setError('');setReused(false);setAnswer('');setSources([]);setCitedIds([]);
    try {
      const response=await apiFetch('/api/answer',{method:'POST',headers:{'content-type':'application/json'},signal:abort.signal,
        body:JSON.stringify({question,...(category?{category}:{}),...(from?{date_from:from}:{}),...(to?{date_to:to}:{})})});
      if(!response.ok){let data;try{data=await response.json();}catch{}throw new Error(data?.detail||`Answer service failed (${response.status})`);}
      const reader=response.body.getReader(),decoder=new TextDecoder();let buffer='',text='',evidence=[],completed=false;
      while(true){const {value,done}=await reader.read();buffer+=decoder.decode(value||new Uint8Array(),{stream:!done});
        const lines=buffer.split('\n');buffer=lines.pop()||'';
        for(const line of lines){if(!line.trim())continue;const event=JSON.parse(line);
          if(event.type==='cache')setReused(true);
          if(event.type==='stage'&&event.message)setStageMessage(event.message);
          if(event.type==='sources'){evidence=event.sources;setSources(evidence);}
          if(event.type==='token'){text+=event.text;setAnswer(text);}
          if(event.type==='replace'){text=event.text;setAnswer(text);}
          if(event.type==='error')throw new Error(event.message);
          if(event.type==='done'){
            if((!event.citation_check.identifiers_valid||event.citation_check.section_numbers_anchored===false)&&!event.outside_collection&&!event.insufficient_evidence){setAnswer('');throw new Error('The draft failed its citation or section-number checks and has been withheld. Review the evidence below or retry.');}
            completed=true;
            setCitedIds(Array.isArray(event.citation_check?.cited_identifiers)?event.citation_check.cited_identifiers:[]);
            if(event.citation_check.uncited_legal_paragraphs?.length&&!event.outside_collection&&!event.insufficient_evidence)setError('Some statements may lack source citations. Treat this as a research draft and verify the original passages below.');
            setStatus('done');
          }
        }
        if(done)break;
      }
      if(!completed)throw new Error('Generation stopped before the draft completed. Please retry.');
    }catch(e){if(e.name!=='AbortError'&&controller.current===abort){setAnswer('');setError(e.message);setStatus('error');}}
  };
  useEffect(()=>{
    setError('');setReused(false);setAnswer('');setSources([]);setCitedIds([]);setStageMessage('');setStatus('idle');if(automatic)run();
    return()=>controller.current?.abort();
  },[key,automatic]);

  const hasModelSelection=sources.some(s=>s.selected_by_model===true);
  const selectedSources=hasModelSelection
    ? sources.filter(s=>s.selected_by_model===true)
    : (citedIds.length?sources.filter(s=>citedIds.includes(s.citation)):[]);
  const selectedSet=new Set(selectedSources.map(s=>s.citation));
  const otherSources=sources.filter(s=>!selectedSet.has(s.citation));

  return <section className="answer-panel" aria-label="AI legal research answer">
    <div className="answer-heading">
      <div>
        <p className="eyebrow">QWEN 3.5 4B · LORA V3 EVIDENCE-GROUNDED ANSWER</p>
        <h2><Sparkles size={20}/>Answer</h2>
      </div>
      {status!=='working'&&<button type="button" className="btn secondary" onClick={run}>{status==='idle'?<Sparkles size={16}/>:<RotateCcw size={16}/>} {status==='idle'?(privatePreview?'Generate answer':'Ask AI'):'Ask again'}</button>}
    </div>
    <p className="answer-notice">AI-generated legal research answer grounded strictly in selected passages from the collection. Always verify the supporting sources linked below.</p>
    {reused&&<p className="answer-status">Showing a cached answer for this question and source set.</p>}
    {status==='idle'&&<p>Ask a consumer-law question to get a source-grounded answer backed by Supreme Court judgments and statutory provisions.</p>}
    {status==='working'&&<p className="answer-status" role="status"><span className="spinner"/> {answer?'Writing answer from verified sources…':(stageMessage||'Selecting verified legal sources with Qwen 4B LoRA… This CPU server typically takes 30–60 seconds.')}</p>}
    {error&&<div className="answer-error" role="alert">{error}</div>}
    {answer&&<CitedText text={answer} sources={sources}/>}
    {selectedSources.length>0&&<div className="answer-based-on">
      <div className="answer-based-on-head">
        <div>
          <p className="eyebrow">SUPPORTING EVIDENCE</p>
          <h3>Sources this answer is based on</h3>
        </div>
        <span className="small-label">{selectedSources.length} verified {selectedSources.length===1?'source':'sources'}</span>
      </div>
      <div className="answer-source-list">
        {selectedSources.map(source=><SourceEvidenceCard key={source.citation} source={source}/>)}
      </div>
    </div>}
    {otherSources.length>0&&<details className="answer-sources">
      <summary>{selectedSources.length>0?`Other retrieved excerpts inspected (${otherSources.length})`:`Inspect the ${otherSources.length} retrieved excerpts supplied to Qwen`}</summary>
      {otherSources.map(source=><article key={source.citation}><h3><Link to={`/case/${source.document_id}?page=${source.page_number}&passage=${encodeURIComponent(source.passage_id)}`}>[{source.citation}] {source.document.title}</Link></h3><p>PDF page {source.page_number}{source.section_number?` · Section ${source.section_number}`:''} · {source.document.date||'Date not recorded'} · {source.document.version_note||source.purpose}</p><blockquote>{source.context_excerpt}</blockquote><Link className="btn text-btn" to={`/case/${source.document_id}?page=${source.page_number}&passage=${encodeURIComponent(source.passage_id)}`}><BookOpen size={16}/>Read original context</Link></article>)}
    </details>}
  </section>;
}
