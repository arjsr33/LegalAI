import React, {createContext, useContext, useEffect, useRef, useState, useSyncExternalStore} from 'react';
import {createRoot} from 'react-dom/client';
import {BrowserRouter, Link, NavLink, useLocation, useSearchParams} from 'react-router-dom';
import {Search, BookOpen, Bookmark, Scale, PanelsTopLeft, ChartNoAxesCombined, ShieldCheck, FolderOpen, FileText, Check, X, Download, ExternalLink, SlidersHorizontal, ChevronLeft, ChevronRight, Plus, Trash2, House, Package, Umbrella, CircleHelp, Menu, RotateCcw, Quote, CheckCheck, Layers, NotebookPen, CircleAlert, Sparkles} from 'lucide-react';
import './styles.css';
import {createPacketStore} from './packetStore.js';
import ScenarioAnswer from './ScenarioAnswer.jsx';
import {researchMode} from './researchMode.js';
import {apiURL, apiFetch, subscribeApiUnauthorized} from './api.js';

export const roles = {FAC:'Facts',ARG_PETITIONER:'Petitioner arguments',ARG_RESPONDENT:'Respondent arguments',ANALYSIS:'Court analysis',ISSUE:'Issue',RPC:'Final order',RATIO:'Legal principle',RLC:'Lower court ruling',PRE_RELIED:'Precedent relied upon',PRE_NOT_RELIED:'Other precedent',STA:'Statute reference',PREAMBLE:'Preamble',NONE:'Other material'};
const matters = {housing:{name:'Housing & builders',short:'Housing',icon:House,color:'blue',description:'Possession delays, refunds and builder–buyer disputes'},goods_warranty:{name:'Goods & warranties',short:'Goods & warranties',icon:Package,color:'amber',description:'Defective products, repairs and warranty disputes'},insurance:{name:'Insurance claims',short:'Insurance',icon:Umbrella,color:'violet',description:'Claim repudiation, policy terms and notice disputes'},statute:{name:'Statutory references',short:'Reference act',icon:BookOpen,color:'slate',description:'Three dated legislative reference copies'}};
const AppContext = createContext(null);
const useDesk=()=>useContext(AppContext);
const passageId = p=>p.passage_id||p.id;
const docId = p=>p.document_id||p.document?.id;
const pdfURL=id=>apiURL(`/api/documents/${encodeURIComponent(id)}/pdf`);
const fmtDate=value=>value?new Date(`${value}T00:00:00`).toLocaleDateString('en-IN',{day:'numeric',month:'short',year:'numeric'}):'Date not recorded';
const excerpt=(text,n=600)=>text?.length>n?text.slice(0,n).trimEnd()+'…':text;
async function request(url,options={}) {
  const headers=new Headers(options.headers);
  if(options.body!==undefined&&!headers.has('Content-Type'))headers.set('Content-Type','application/json');
  const response=await apiFetch(url,{...options,headers});
  if(!response.ok){let detail;try{const data=await response.json();detail=typeof data.detail==='string'?data.detail:data.error;}catch{}const error=new Error(detail||`Request failed (${response.status})`);error.status=response.status;throw error;}
  return response.status===204?null:response.json();
}
function Loading({text='Loading source evidence…'}){return <div className="loading" role="status"><span className="spinner"/>{text}</div>;}
function ErrorNotice({error,retry}){return <div className="error-notice" role="alert"><CircleAlert size={22}/><div><strong>We couldn’t load this view</strong><p>{error.message||String(error)}</p>{retry&&<button className="btn secondary mt-3" onClick={retry}>Try again</button>}</div></div>;}
function Empty({title,children,icon:Icon=Search}){return <div className="empty"><Icon size={32} strokeWidth={1.3}/><h2>{title}</h2><p>{children}</p></div>;}
function MatterTag({category}){const m=matters[category]||matters.statute;return <span className={`matter-tag ${m.color}`}><m.icon size={13}/>{m.short}</span>;}
function RoleTag({passage}){return passage.corrected_role?<span className="role-tag reviewed"><CheckCheck size={13}/>Your label: {roles[passage.corrected_role]}</span>:passage.predicted_role?<span className="role-tag">Predicted: {roles[passage.predicted_role]||passage.predicted_role}</span>:<span className="role-tag">{({report_material:'Report material',statute:'Reference text'})[passage.region]||'Source passage'}</span>;}
function SourceMeta({document:doc,page}){return <div className="source-meta"><span>{doc.kind==='statute'?'Government reference':'Supreme Court of India'}</span><i/> <span>{fmtDate(doc.date)}</span>{page&&<><i/><span>PDF page {page}</span></>}</div>;}
function MarkText({text,query}){const words=[...new Set((query?.match(/[a-zA-Z]{4,}/g)||[]).map(w=>w.toLowerCase()))];if(!words.length)return text;const split=text.split(new RegExp(`(\\b(?:${words.join('|')})\\b)`,'gi'));return split.map((s,i)=>words.includes(s.toLowerCase())?<mark key={i}>{s}</mark>:s);}
function SaveButton({passage,compact=false}){const {workspace,togglePin,busyPins}=useDesk();const id=passageId(passage);const saved=workspace.pins.some(p=>passageId(p)===id);return <button className={`btn ${compact?'icon-label':'secondary'} ${saved?'saved':''}`} disabled={busyPins.includes(id)} onClick={()=>togglePin(passage)} aria-label={saved?'Remove saved passage':'Save passage'}>{saved?<Check size={16}/>:<Bookmark size={16}/>}<span>{saved?'Saved':'Save passage'}</span></button>;}
function CompareButton({id}){const {compares,toggleCompare}=useDesk();return <button className={`btn icon-label ${compares.includes(id)?'saved':''}`} onClick={()=>toggleCompare(id)}>{compares.includes(id)?<Check size={16}/>:<Plus size={16}/>}<span>{compares.includes(id)?'Selected for comparison':'Compare case'}</span></button>;}
function PageIntro({eyebrow,title,description,children}){return <div className="page-intro"><div><p className="eyebrow">{eyebrow}</p><h1>{title}</h1>{description&&<p className="page-description">{description}</p>}</div>{children}</div>;}
function ResultCard({passage:p,query}){const doc=p.document;return <article className="result-card"><div className="flex flex-wrap gap-2 items-center"><MatterTag category={doc.category}/><RoleTag passage={p}/></div><h3><Link to={`/case/${doc.id}?page=${p.page_number}&passage=${encodeURIComponent(passageId(p))}`}>{doc.title}</Link></h3><SourceMeta document={doc} page={p.page_number}/><blockquote><MarkText text={excerpt(p.text)} query={query}/></blockquote><div className="card-actions"><Link className="btn text-btn" to={`/case/${doc.id}?page=${p.page_number}&passage=${encodeURIComponent(passageId(p))}`}><BookOpen size={16}/>Read source page</Link><div className="flex gap-2 flex-wrap"><SaveButton passage={p} compact/><CompareButton id={doc.id}/></div></div></article>;}
function DocumentCard({doc}){const {compares,toggleCompare}=useDesk();return <article className="document-card"><div className="flex justify-between items-start gap-2"><MatterTag category={doc.category}/><span className="page-count">{doc.page_count} pages</span></div><h3><Link to={`/case/${doc.id}`}>{doc.title}</Link></h3><SourceMeta document={doc}/>{doc.kind==='statute'&&<p className="version-inline">{excerpt(doc.version_note,160)}</p>}<div className="card-actions"><Link to={`/case/${doc.id}`} className="btn text-btn"><BookOpen size={16}/>Open document</Link>{doc.kind!=='statute'&&<button className="btn square" aria-label={compares.includes(doc.id)?'Remove from comparison':'Add to comparison'} onClick={()=>toggleCompare(doc.id)}>{compares.includes(doc.id)?<Check size={17}/>:<Plus size={17}/>}</button>}</div></article>;}

function DemoSignIn({onSignedIn,notice,preview=false,accountAuthEnabled=false}){
  const [mode,setMode]=useState(accountAuthEnabled?'login':'legacy');
  const [name,setName]=useState(''),[username,setUsername]=useState(''),[password,setPassword]=useState(''),[inviteCode,setInviteCode]=useState('');
  const [busy,setBusy]=useState(false),[error,setError]=useState('');
  const switchMode=next=>{setMode(next);setError('');setPassword('');};
  const submit=async event=>{
    event.preventDefault();setBusy(true);setError('');
    try{
      if(mode==='register'){
        await request('/api/auth/register',{method:'POST',body:JSON.stringify({name:name.trim(),username:username.trim(),password,invite_code:inviteCode.trim()})});
      }else if(mode==='login'){
        await request('/api/auth/login',{method:'POST',body:JSON.stringify({username:username.trim(),password})});
      }else{
        await request('/api/session',{method:'POST',body:JSON.stringify(preview?{password,preview:true}:{password})});
      }
      const session=await request('/api/session');
      if(!session.authenticated)throw new Error('The sign-in session was not retained. Open the configured project website and sign in again.');
      if(preview&&session.answer_preview_enabled!==true)throw new Error('The signed-in session does not have preview access.');
      onSignedIn(session);
    }catch(cause){setError(cause.message);}finally{setPassword('');setBusy(false);}
  };
  const isAccountMode=mode==='login'||mode==='register';
  const title=mode==='register'?'Create your account':mode==='login'?'Sign in to Bharat Legal AI':preview?'Private Qwen preview':'Open the research desk';
  const subtitle=mode==='register'
    ?'Enter your invite code to create an account with access to AI legal answers, source search and research packets.'
    :mode==='login'
      ?'Sign in with your username and password to access AI legal answers, source search and research packets.'
      :preview
        ?'Sign in with the maintainer password to draft answers with citations to original sources.'
        :'This demonstration uses one shared workspace. Notes and saved passages are visible to other authorised viewers.';
  return <form className="demo-signin" onSubmit={submit}>
    <p className="eyebrow">INDIAN CONSUMER DISPUTE RESEARCH</p>
    <h1>{title}</h1>
    <p>{subtitle}</p>
    {accountAuthEnabled&&isAccountMode&&<div className="segmented auth-tabs" role="tablist" aria-label="Authentication mode">
      <button type="button" role="tab" aria-selected={mode==='login'} className={mode==='login'?'active':''} onClick={()=>switchMode('login')} disabled={busy}>Sign in</button>
      <button type="button" role="tab" aria-selected={mode==='register'} className={mode==='register'?'active':''} onClick={()=>switchMode('register')} disabled={busy}>Create account</button>
    </div>}
    {notice&&<p role="status">{notice}</p>}
    {mode==='register'&&<div className="auth-field">
      <label htmlFor="auth-name">Name</label>
      <input id="auth-name" type="text" autoComplete="name" minLength={2} maxLength={100} value={name} onChange={event=>setName(event.target.value)} disabled={busy} placeholder="Your name" required/>
    </div>}
    {isAccountMode&&<div className="auth-field">
      <label htmlFor="auth-username">Username</label>
      <input id="auth-username" type="text" autoComplete="username" autoCapitalize="none" spellCheck={false} minLength={3} maxLength={32} pattern="[A-Za-z0-9][A-Za-z0-9._-]{1,30}[A-Za-z0-9]" title="3–32 characters: letters, numbers, '.', '_' or '-'" value={username} onChange={event=>setUsername(event.target.value)} disabled={busy} placeholder={mode==='register'?'Choose a username':'Your username'} required/>
    </div>}
    <div className="auth-field">
      <label htmlFor="demo-password">{isAccountMode?'Password':preview?'Maintainer password':'Demonstration password'}</label>
      <input id="demo-password" type="password" autoComplete={mode==='register'?'new-password':'current-password'} minLength={mode==='register'?8:undefined} maxLength={mode==='register'?72:undefined} value={password} onChange={event=>setPassword(event.target.value)} disabled={busy} placeholder={mode==='register'?'At least 8 characters':''} required/>
    </div>
    {mode==='register'&&<div className="auth-field">
      <label htmlFor="auth-invite">Invite code</label>
      <input id="auth-invite" type="text" autoComplete="off" value={inviteCode} onChange={event=>setInviteCode(event.target.value)} disabled={busy} placeholder="Enter your invite code" required/>
    </div>}
    {error&&<p className="answer-error" role="alert">{error}</p>}
    <button className="btn primary" type="submit" disabled={busy||!password||(isAccountMode&&!username.trim())||(mode==='register'&&(!name.trim()||!inviteCode.trim()))}>
      {busy?(mode==='register'?'Creating account…':'Signing in…'):mode==='register'?'Create account':mode==='login'?'Sign in':preview?'Open private preview':'Sign in'}
    </button>
    {accountAuthEnabled&&<button type="button" className="btn text-btn auth-switch" onClick={()=>switchMode(isAccountMode?'legacy':'login')} disabled={busy}>
      {isAccountMode?'Use workspace access password instead':'Back to account sign in'}
    </button>}
    {preview&&!isAccountMode&&<Link to="/research" className="btn text-btn">Open evidence search</Link>}
  </form>;
}

function App(){
  const [session,setSession]=useState(null),[sessionError,setSessionError]=useState(null),[sessionNotice,setSessionNotice]=useState(''),[signingOut,setSigningOut]=useState(false);
  const [stats,setStats]=useState(null),[workspace,setWorkspace]=useState({title:'My research packet',notes:'',pins:[]});
  const [packetStore]=useState(()=>createPacketStore(async payload=>{const saved=await request('/api/workspace',{method:'PATCH',body:JSON.stringify(payload)});setWorkspace(current=>({...current,title:saved.title,notes:saved.notes,updated_at:saved.updated_at}));}));
  const packetState=useSyncExternalStore(packetStore.subscribe,packetStore.getSnapshot);
  const [compares,setCompares]=useState(()=>{try{return JSON.parse(localStorage.getItem('consumer-case-comparison')||'[]').slice(0,3);}catch{return [];}});
  const [busyPins,setBusyPins]=useState([]),[notification,setNotification]=useState(''),[error,setError]=useState(null),[mobileMenu,setMobileMenu]=useState(false);
  const location=useLocation(),toastTimer=useRef(null);
  const toast=message=>{setNotification(message);clearTimeout(toastTimer.current);toastTimer.current=setTimeout(()=>setNotification(''),4200);};
  const checkSession=()=>{setSessionError(null);return request('/api/session').then(setSession).catch(setSessionError);};
  useEffect(()=>{checkSession();return()=>clearTimeout(toastTimer.current);},[]);
  useEffect(()=>subscribeApiUnauthorized(()=>{
    setSession(current=>current?.authenticated?{...current,authenticated:false,answer_preview_enabled:false}:current);
    setSessionNotice('Your session has ended. Notes entered in this tab are retained; sign in again to continue saving.');
  }),[]);
  useEffect(()=>{if(!session?.authenticated)return;let active=true;setError(null);Promise.all([request('/api/stats'),request('/api/workspace')]).then(([s,w])=>{if(active){setStats(s);setWorkspace(w);packetStore.initialize(w);}}).catch(cause=>active&&setError(cause));return()=>{active=false;};},[session?.authenticated]);
  useEffect(()=>{localStorage.setItem('consumer-case-comparison',JSON.stringify(compares));},[compares]);
  useEffect(()=>{setMobileMenu(false);window.scrollTo({top:0,behavior:'instant'});},[location.pathname]);
  const toggleCompare=id=>setCompares(current=>{if(current.includes(id))return current.filter(d=>d!==id);if(current.length>=3){toast('Choose up to three cases for comparison.');return current;}return [...current,id];});
  const togglePin=async p=>{const id=passageId(p);if(busyPins.includes(id))return;setBusyPins(current=>[...current,id]);const saved=workspace.pins.some(x=>passageId(x)===id);try{const next=await request('/api/workspace/pins'+(saved?'/'+encodeURIComponent(id):''),{method:saved?'DELETE':'POST',...(!saved?{body:JSON.stringify({passage_id:id})}:{})});setWorkspace(next);toast(saved?'Passage removed from your packet.':'Source passage saved to your packet.');}catch(e){toast(e.message);}finally{setBusyPins(current=>current.filter(x=>x!==id));}};
  const sharedDemo=Boolean(session?.authentication_required);
  const answerPreviewEnabled=session?.authenticated===true&&session.answer_preview_enabled===true;
  const previewSignIn=sharedDemo&&location.pathname==='/preview'&&!answerPreviewEnabled;
  const nav=[
    {path:'/research',label:'Evidence search',icon:Search},
    ...(sharedDemo&&answerPreviewEnabled?[{path:'/preview',label:'Ask Qwen',icon:Sparkles}]:[]),
    {path:'/library',label:'Source library',icon:LibraryIcon},
    {path:'/compare',label:'Case comparison',icon:PanelsTopLeft},
    {path:'/packet',label:'Research packet',icon:NotebookPen},
    {path:'/methods',label:'Model & evidence',icon:ChartNoAxesCombined},
  ];
  const active=nav.find(n=>location.pathname.startsWith(n.path))?.label||(location.pathname.startsWith('/case/')?'Source reader':'Evidence search');
  const signOut=async()=>{setSigningOut(true);try{await packetStore.flush().catch(()=>{});await request('/api/session',{method:'DELETE'});setSession(current=>({...current,authenticated:false,answer_preview_enabled:false}));setSessionNotice('You have signed out. Any unsaved notes remain in this tab until you reload.');}catch(cause){toast(cause.message);}finally{setSigningOut(false);}};
  if(!session?.authenticated||previewSignIn)return <main className="auth-shell">
    <title>Bharat Legal AI · Consumer Dispute Research</title>
    <Link className="auth-brand" to="/research"><Scale size={26}/>Bharat Legal AI</Link>
    {sessionError?<ErrorNotice error={sessionError} retry={checkSession}/>:!session
      ?<Loading text="Connecting to the research desk…"/>
      :<DemoSignIn key={`${previewSignIn?'preview':'demo'}-${session.account_auth_enabled?'acct':'legacy'}`} preview={previewSignIn} accountAuthEnabled={Boolean(session.account_auth_enabled)} notice={sessionNotice}
        onSignedIn={value=>{setSession(value);setSessionNotice('');}}/>}
    <p className="auth-credit">Created as part of the <strong>Amity University MCA Final Semester Major Project</strong> — by <strong>Arjun K</strong>.</p>
  </main>;
  return <AppContext.Provider value={{stats,workspace,setWorkspace,packetStore,packetState,compares,setCompares,toggleCompare,togglePin,busyPins,toast,sharedDemo,answerPreviewEnabled}}>
    <title>{`${active} · Bharat Legal AI | Consumer Dispute Research`}</title>
    <a className="skip-link" href="#main">Skip to research workspace</a>
    <aside id="desk-navigation" className={`sidebar ${mobileMenu?'open':''}`}><Link className="brand" to="/research"><span className="brand-symbol"><Scale size={25} strokeWidth={1.5}/></span><div><strong>Bharat Legal AI<span className="brand-dot">.</span></strong><span>CONSUMER DISPUTE RESEARCH</span></div></Link><div className="workspace-label">RESEARCH WORKSPACE</div><nav aria-label="Main navigation">{nav.map(n=><NavLink key={n.path} to={n.path} className={({isActive})=>`nav-link ${isActive?'active':''}`}><n.icon size={19}/><span>{n.label}</span>{n.path==='/packet'&&<b>{workspace.pins.length}</b>}</NavLink>)}</nav><div className="sidebar-scope"><span className="eyebrow">OUR FOCUS</span><p>Indian consumer disputes.</p><ul><li><House size={16}/>Housing & builders</li><li><Package size={16}/>Goods & warranties</li><li><Umbrella size={16}/>Insurance claims</li></ul><Link to="/methods">View collection & limitations <CircleHelp size={15}/></Link></div><div className="sidebar-bottom"><ShieldCheck size={18}/><div><strong>{sharedDemo?'Shared demonstration':'Local research desk'}</strong><span>{sharedDemo?'Notes visible to authorised viewers.':'Source evidence. Human review.'}</span></div></div></aside>
    {mobileMenu&&<button className="mobile-backdrop" aria-label="Close navigation" onClick={()=>setMobileMenu(false)}/>}
    <div className="app-shell"><header className="topbar"><div className="flex items-center gap-3"><button className="btn square mobile-toggle" aria-label="Toggle navigation" aria-expanded={mobileMenu} aria-controls="desk-navigation" onClick={()=>setMobileMenu(!mobileMenu)}><Menu size={20}/></button><span className="topbar-parent">Consumer research</span><span className="topbar-divider">/</span><strong>{active}</strong></div><div className="flex items-center gap-3">{session?.user&&<span className="topbar-user" title={session.user.username?`@${session.user.username}`:session.user.name}>{session.user.name||session.user.username}</span>}<Link className="packet-link" to="/packet"><Bookmark size={16}/><span>My packet</span><b>{workspace.pins.length}</b></Link>{sharedDemo&&<button className="btn secondary" disabled={signingOut} onClick={signOut}>{signingOut?'Signing out…':'Sign out'}</button>}</div></header>
    <main id="main">{error?<div className="content"><ErrorNotice error={error}/></div>:!stats?<Loading text="Opening your research desk…"/>:<RoutesView/>}</main><footer className="app-footer"><span>Bharat Legal AI <b>·</b> Indian Consumer Dispute Research</span><span>Selected sources. Reviewable predictions. Research support.</span></footer></div>
    {compares.length>0&&<div className="compare-dock"><div className="dock-icon"><PanelsTopLeft size={21}/></div><div><strong>{compares.length} {compares.length===1?'case':'cases'} selected</strong><span>Compare facts, arguments & orders</span></div><button className="btn dock-clear" onClick={()=>setCompares([])}>Clear</button><Link className={`btn primary ${compares.length<2?'disabled':''}`} to="/compare" aria-disabled={compares.length<2}>Compare cases</Link></div>}
    {notification&&<div className="toast" role="status"><Check size={18}/>{notification}</div>}
  </AppContext.Provider>;
}
const LibraryIcon=FolderOpen;
function RoutesView(){
  const {pathname}=useLocation();
  const {sharedDemo,answerPreviewEnabled}=useDesk();
  if(pathname==='/preview'&&sharedDemo&&answerPreviewEnabled)return <QwenPreview/>;
  if(pathname.startsWith('/case/'))return <Reader/>;
  if(pathname==='/library')return <Library/>;
  if(pathname==='/compare')return <Compare/>;
  if(pathname==='/packet')return <Packet/>;
  if(pathname==='/methods')return <Methods/>;
  return <Research/>;
}

function QwenPreview(){
  const [input,setInput]=useState('');
  const [question,setQuestion]=useState('');
  return <div className="content">
    <PageIntro title="Ask Qwen" description="Get a source-grounded answer backed by Supreme Court consumer judgments and dated statutes."/>
    <form className="search-workbench" onSubmit={event=>{event.preventDefault();setQuestion(input.trim());}}>
      <label htmlFor="preview-question" className="search-heading">Your legal research question</label>
      <div className="search-box scenario-box">
        <textarea id="preview-question" rows={3} maxLength={2000} autoComplete="off" value={input}
          onChange={event=>setInput(event.target.value)} placeholder="What did the Supreme Court hold in Pioneer Urban about one-sided flat buyer agreements?" required/>
        <button type="submit" className="btn primary" disabled={input.trim().length<3}>Ask AI</button>
      </div>
    </form>
    {question&&<>
      <p className="query-description">Question: {question}</p>
      <ScenarioAnswer question={question} automatic privatePreview/>
    </>}
  </div>;
}

function Research(){
  const {stats,answerPreviewEnabled}=useDesk();const [params,setParams]=useSearchParams();const query=params.get('q')||'';const [input,setInput]=useState(query),[data,setData]=useState(null),[documents,setDocuments]=useState([]),[busy,setBusy]=useState(false),[error,setError]=useState(null),[filtersOpen,setFiltersOpen]=useState(false);
  const requestedMode=params.get('mode');
  const aiAnswersEnabled=answerPreviewEnabled===true;
  const mode=researchMode(requestedMode,aiAnswersEnabled);
  const category=params.get('category')||'',role=params.get('role')||'',offset=Number(params.get('offset')||0),from=params.get('date_from')||'',to=params.get('date_to')||'';
  useEffect(()=>setInput(query),[query]);
  useEffect(()=>{let active=true;setError(null);if(mode==='keyword'&&query.length>500){setBusy(false);setData(null);setError(new Error('Keyword search accepts up to 500 characters. Shorten the question or switch back to Similar passages.'));return()=>{active=false;};}if(!query){setBusy(false);setData(null);request('/api/documents?'+new URLSearchParams({limit:'6',...(category?{category}:{})})).then(d=>active&&setDocuments(d.documents)).catch(e=>active&&setError(e));return()=>{active=false;};}if(mode==='answer'){setBusy(false);setData(null);return()=>{active=false;};}setBusy(true);const p=new URLSearchParams(params);p.set('limit','20');request((mode==='keyword'?'/api/search?':'/api/scenario?')+p).then(d=>active&&setData(d)).catch(e=>active&&setError(e)).finally(()=>active&&setBusy(false));return()=>{active=false;};},[params.toString(),mode]);
  const change=(key,value)=>{const next=new URLSearchParams(window.location.search);value?next.set(key,value):next.delete(key);next.delete('offset');setParams(next);};
  const submit=(q,form=null)=>{const next=new URLSearchParams(window.location.search);q?next.set('q',q):next.delete('q');if(form)for(const [key,value]of new FormData(form))if(['category','role','date_from','date_to'].includes(key)){value?next.set(key,String(value)):next.delete(key);}next.delete('offset');setParams(next);};
  return <div className={`content research-page ${query?'has-query':''}`}>{query&&<h1 className="sr-only">Research results</h1>}<section className="research-hero"><div><div className="hero-kicker"><span className="tiny-rule"/>INDIAN CONSUMER DISPUTES</div><h1>Find the case.<br/>Keep the <em>evidence.</em></h1><p>A focused workspace for researching housing, product warranty and insurance disputes—with the original judgment always in reach.</p></div><div className="hero-evidence" aria-label="Research workflow"><div className="evidence-top"><FileText size={19}/><span>SOURCE-FIRST RESEARCH</span></div><div className="evidence-line"><span>Ask a legal question</span><Sparkles size={17}/></div><div className="evidence-line"><span>Verify the cited judgment page</span><BookOpen size={17}/></div><div className="evidence-line"><span>Build a cited research packet</span><Bookmark size={17}/></div><div className="evidence-foot"><ShieldCheck size={14}/>Every answer links back to source evidence.</div></div></section>
    <form className="search-workbench" onSubmit={e=>{e.preventDefault();submit(input.trim(),e.currentTarget);}}><div className="search-mode-heading"><label htmlFor="research-query" className="search-heading">{mode==='answer'?'Ask a consumer-law question':mode==='scenario'?'What happened?':'What are you researching?'}</label><div className="segmented search-modes" aria-label="Search method">{aiAnswersEnabled&&<button type="button" className={mode==='answer'?'active':''} aria-pressed={mode==='answer'} onClick={()=>change('mode','answer')}>AI answer</button>}<button type="button" className={mode==='scenario'?'active':''} aria-pressed={mode==='scenario'} onClick={()=>change('mode','scenario')}>Similar passages</button><button type="button" className={mode==='keyword'?'active':''} aria-pressed={mode==='keyword'} onClick={()=>change('mode','keyword')}>Keyword search</button></div></div><div className={`search-box ${mode!=='keyword'?'scenario-box':''}`}><Search size={22}/>{mode!=='keyword'?<textarea id="research-query" rows={3} maxLength={2000} value={input} onChange={e=>setInput(e.target.value)} placeholder={mode==='answer'?'Ask a legal question — e.g. What did the Supreme Court hold in Pioneer Urban about one-sided builder agreements and delayed possession?':'I paid for a flat years ago. The handover keeps getting pushed back, and I want my money returned…'}/>:<input id="research-query" type="search" maxLength={500} value={input} onChange={e=>setInput(e.target.value)} placeholder="Try delayed possession, warranty repair, insurance notice…" autoComplete="off"/>}<button type="submit" className="btn primary">{mode==='answer'?'Ask AI':'Find evidence'}</button></div><p className="search-method-note">{mode==='answer'?'Qwen 4B LoRA selects verified passages from the collection and writes a clear answer with the supporting sources shown directly below.':mode==='scenario'?'Searches for similar meaning using a local pretrained model. Results are source passages to inspect, not a decision about your case.':'Ranks passages by matching words. Useful for exact legal terms, case names and citations.'}</p><div className="search-tools"><div className="search-examples"><span>TRY</span>{(mode==='answer'?[['Pioneer Urban one-sided clauses','What did the Supreme Court hold in Pioneer Urban v. Govindan Raghavan about one-sided clauses in flat buyer agreements?'],['Defective vehicle warranty','When can a consumer claim replacement or refund for a defective vehicle under warranty?'],['Insurance delayed intimation','Can an insurer reject a theft or accident claim solely for delayed intimation?']]:[['Delayed possession','delayed possession refund'],['Vehicle warranty','defective vehicle warranty repair'],['Insurance notice','insurance claim delayed intimation']]).map(([label,q])=><button type="button" key={q} onClick={()=>submit(q)}>{label}</button>)}</div><button type="button" className={`filter-toggle ${filtersOpen?'active':''}`} onClick={()=>setFiltersOpen(!filtersOpen)} aria-expanded={filtersOpen}><SlidersHorizontal size={16}/>Filters{[category,role,from,to].filter(Boolean).length>0&&<b>{[category,role,from,to].filter(Boolean).length}</b>}</button></div>{filtersOpen&&<div className="filter-panel"><label>Matter<select name="category" aria-label="Matter filter" value={category} onChange={e=>change('category',e.target.value)}><option value="">All matters</option>{Object.entries(matters).map(([key,m])=><option value={key} key={key}>{m.name}</option>)}</select></label><label>Passage role<select name="role" aria-label="Passage role filter" value={role} onChange={e=>change('role',e.target.value)}><option value="">All roles</option>{Object.entries(roles).map(([key,label])=><option value={key} key={key}>{label}</option>)}</select></label><label>From<input type="date" name="date_from" aria-label="From date" value={from} onChange={e=>change('date_from',e.target.value)}/></label><label>Through<input type="date" name="date_to" aria-label="Through date" value={to} onChange={e=>change('date_to',e.target.value)}/></label><button className="btn text-btn" type="button" onClick={()=>setParams({...(query?{q:query}:{}),mode})}><RotateCcw size={15}/>Reset</button></div>}</form>
    {!aiAnswersEnabled&&requestedMode==='answer'&&<p className="answer-status" role="status">AI answers are unavailable in this workspace. Similar passages are selected.</p>}
    {query&&mode==='answer'&&<ScenarioAnswer question={query} category={category} from={from} to={to} automatic/>}
    {!(query&&mode==='answer')&&<div className="research-layout"><section className="min-w-0">{busy?<Loading text="Searching the collection…"/>:error?<ErrorNotice error={error}/>:query&&data?<><div className="section-heading"><div><p className="eyebrow">SOURCE PASSAGES</p><h2>{mode!=='keyword'?'Related source passages':`${data.total} matching ${data.total===1?'passage':'passages'}`}</h2><p className="query-description">For “{excerpt(query,160)}”</p>{mode!=='keyword'&&<p>Nearest passages can concern different facts. Check the reasoning and final order in context.</p>}</div>{data.total>0&&<span className="small-label">{offset+1}–{Math.min(offset+data.results.length,data.total)} shown</span>}</div>{data.results.length?<><div className="results-list">{data.results.map(p=><ResultCard key={passageId(p)} passage={p} query={mode==='keyword'?query:''}/>)}</div><div className="pagination">{offset>0&&<button className="btn secondary" onClick={()=>{const n=new URLSearchParams(params);n.set('offset',String(Math.max(0,offset-20)));setParams(n);}}><ChevronLeft size={16}/>Previous results</button>}{offset+data.results.length<data.total&&<button className="btn secondary" onClick={()=>{const n=new URLSearchParams(params);n.set('offset',String(offset+20));setParams(n);}}>Next results<ChevronRight size={16}/></button>}</div></>:<Empty title="No matching passages">Try fewer search terms or a broader matter filter. This selected collection may not cover your issue.</Empty>}</>:<><div className="section-heading"><div><p className="eyebrow">START WITH A SOURCE</p><h2>Explore the collection</h2></div><Link to="/library" className="btn text-btn">View all sources</Link></div><div className="document-grid">{documents.map(doc=><DocumentCard doc={doc} key={doc.id}/>)}</div></>}</section><aside className="collection-panel"><div className="collection-heading"><Layers size={18}/><h2>A deliberate focus</h2></div><p>Three areas of consumer law. A selected collection you can inspect.</p>{Object.entries(matters).filter(([key])=>key!=='statute').map(([key,m])=><button key={key} className={`matter-row ${category===key?'chosen':''}`} onClick={()=>change('category',category===key?'':key)}><span className={`matter-icon ${m.color}`}><m.icon size={19}/></span><span><strong>{m.name}</strong><small>{stats.categories?.[key]??'—'} judgments</small></span><ChevronRight size={15}/></button>)}<div className="coverage-totals"><span><strong>{stats.judgments}</strong>judgments</span><span><strong>{stats.statutes}</strong>dated acts</span><span><strong>13</strong>role labels</span></div><div className="coverage-note"><CircleHelp size={18}/><p>Predicted roles help organize text. Read the source before drawing a legal conclusion.</p></div><Link to="/methods" className="collection-methods">How the model works</Link></aside></div>}
  </div>;
}

function Library(){const [params,setParams]=useSearchParams(),[docs,setDocs]=useState([]),[loading,setLoading]=useState(true),[error,setError]=useState(null),[title,setTitle]=useState('');const category=params.get('category')||'';useEffect(()=>{let active=true;setError(null);setLoading(true);request('/api/documents?'+new URLSearchParams({limit:'100',...(category?{category}:{})})).then(d=>active&&setDocs(d.documents)).catch(e=>active&&setError(e)).finally(()=>active&&setLoading(false));return()=>{active=false;};},[category]);const shown=docs.filter(d=>d.title.toLowerCase().includes(title.toLowerCase()));return <div className="content"><PageIntro eyebrow="YOUR SOURCE COLLECTION" title="A library built for closer reading." description="Selected Supreme Court judgments and dated legislative references. Every source retains its identity, original PDF and page locations."/><div className="library-controls"><div className="tabs"><button className={!category?'active':''} onClick={()=>setParams({})}>All sources</button>{Object.entries(matters).map(([key,m])=><button key={key} className={category===key?'active':''} onClick={()=>setParams({category:key})}>{m.short}</button>)}</div><div className="mini-search"><Search size={17}/><input type="search" aria-label="Filter case titles" placeholder="Find a case by title" value={title} onChange={e=>setTitle(e.target.value)}/></div></div><div className="section-heading"><span className="small-label">{shown.length} sources in this view</span><span className="small-label">Original PDFs · Source provenance retained</span></div>{loading?<Loading/>:error?<ErrorNotice error={error}/>:shown.length?<div className="library-grid">{shown.map(doc=><DocumentCard key={doc.id} doc={doc}/>)}</div>:<Empty title="No sources match this title">Try a shorter title or another matter.</Empty>}</div>;}

function Reader(){
  const location=useLocation(),id=decodeURIComponent(location.pathname.split('/')[2]||''),[params,setParams]=useSearchParams();const selected=params.get('passage'),page=Math.max(1,Number(params.get('page')||1));
  const [doc,setDoc]=useState(null),[passages,setPassages]=useState([]),[source,setSource]=useState(null),[loading,setLoading]=useState(true),[error,setError]=useState(null),[tab,setTab]=useState('text'),[scope,setScope]=useState('page'),[role,setRole]=useState(''),[reviewBusy,setReviewBusy]=useState(null);const {toast,setWorkspace}=useDesk();const sourceRef=useRef(null);
  useEffect(()=>{let active=true;setLoading(true);setError(null);Promise.all([request(`/api/documents/${id}`),request(`/api/documents/${id}/passages?limit=2000`)]).then(([d,p])=>{if(active){setDoc(d);setPassages(p.passages);}}).catch(e=>active&&setError(e)).finally(()=>active&&setLoading(false));return()=>{active=false;};},[id]);
  useEffect(()=>{let active=true;setSource(null);request(`/api/documents/${id}/pages/${page}`).then(p=>active&&setSource(p)).catch(e=>active&&setError(e));return()=>{active=false;};},[id,page]);
  useEffect(()=>{const container=sourceRef.current,mark=container?.querySelector('mark');if(source&&selected&&mark)container.scrollTop+=mark.getBoundingClientRect().top-container.getBoundingClientRect().top-30;},[source,selected,tab,passages]);
  const changePage=n=>{if(n<1||n>doc.page_count)return;setParams({page:String(n)});};
  const show=p=>{setParams({page:String(p.page_number),passage:passageId(p)});};
  const review=async(p,value)=>{setReviewBusy(passageId(p));try{const changed=await request('/api/corrections',{method:'POST',body:JSON.stringify({passage_id:passageId(p),role:value||null})});setPassages(current=>current.map(item=>passageId(item)===passageId(p)?{...item,...changed}:item));setWorkspace(await request('/api/workspace'));toast('Your review was saved. The model prediction is preserved.');}catch(e){toast(e.message);}finally{setReviewBusy(null);}};
  if(loading)return <Loading/>;if(error)return <div className="content"><ErrorNotice error={error}/></div>;if(!doc)return null;
  const shown=passages.filter(p=>(scope==='all'||p.page_number===page)&&(!role||(p.corrected_role||p.predicted_role)===role)).sort((a,b)=>Number(passageId(b)===selected)-Number(passageId(a)===selected));const selectedPassage=passages.find(p=>passageId(p)===selected);let pageContent=source?.text;
  if(source&&selectedPassage?.page_number===page){const chars=Array.from(source.text),start=selectedPassage.page_start,end=selectedPassage.page_end;if(start>=0&&end<=chars.length)pageContent=<>{chars.slice(0,start).join('')}<mark>{chars.slice(start,end).join('')}</mark>{chars.slice(end).join('')}</>;}
  return <div className="content reader-content"><Link to="/research" className="back-link"><ChevronLeft size={16}/>Evidence search</Link><section className="reader-intro"><MatterTag category={doc.category}/><h1>{doc.title}</h1><SourceMeta document={doc}/><p className="version-note"><CircleHelp size={15}/>{doc.version_note}</p><div className="reader-top-actions"><a className="btn secondary" href={`${pdfURL(id)}#page=${page}`} target="_blank" rel="noopener noreferrer"><FileText size={16}/>Open original PDF</a><a className="btn text-btn" href={doc.source_url} target="_blank" rel="noopener noreferrer"><ExternalLink size={16}/>Source record</a>{doc.kind!=='statute'&&<CompareButton id={id}/>}</div></section><div className="reader-grid"><section className="passages-column"><div className="reader-controls"><div><h2>Source passages</h2><span>{shown.length} of {passages.length} passages</span></div><div className="flex flex-wrap gap-2"><select aria-label="Passage scope" value={scope} onChange={e=>setScope(e.target.value)}><option value="page">Current page</option><option value="all">Whole document</option></select><select aria-label="Filter passage role" value={role} onChange={e=>setRole(e.target.value)}><option value="">All roles</option>{Object.entries(roles).map(([k,v])=><option key={k} value={k}>{v}</option>)}</select></div></div>{shown.length?shown.map(p=><article key={passageId(p)} className={`passage-card ${passageId(p)===selected?'selected':''}`}>{passageId(p)===selected&&<div className="selected-label">SELECTED EVIDENCE</div>}<div className="flex justify-between gap-2 flex-wrap"><RoleTag passage={p}/><span className="small-label">PDF page {p.page_number}</span></div><p className="passage-text">{p.text}</p><div className="card-actions"><button className="btn text-btn" onClick={()=>show(p)}><Quote size={16}/>Show on page</button><SaveButton passage={p} compact/></div>{p.region==='judgment'&&<div className="review-control"><label htmlFor={`role-${passageId(p)}`}>Review passage label</label><select id={`role-${passageId(p)}`} aria-label={`Review label ${passageId(p)}`} value={p.corrected_role||''} disabled={reviewBusy===passageId(p)} onChange={e=>review(p,e.target.value)}><option value="">Use model prediction</option>{Object.entries(roles).map(([k,v])=><option key={k} value={k}>{v}</option>)}</select></div>}</article>):<Empty title="No passages in this view">Choose another role or page, or inspect the original PDF.</Empty>}</section><aside className="original-panel"><div className="original-header"><div><span className="eyebrow">PRIMARY EVIDENCE</span><h2>The original page</h2></div><div className="segmented"><button className={tab==='text'?'active':''} onClick={()=>setTab('text')}>Text</button><button className={tab==='pdf'?'active':''} onClick={()=>setTab('pdf')}>PDF</button></div></div><div className="page-navigation"><button className="btn square" aria-label="Previous source page" disabled={page<=1} onClick={()=>changePage(page-1)}><ChevronLeft size={17}/></button><label>Page <select aria-label="Source page" value={page} onChange={e=>changePage(Number(e.target.value))}>{Array.from({length:doc.page_count},(_,i)=><option key={i} value={i+1}>{i+1}</option>)}</select> of {doc.page_count}</label><button className="btn square" aria-label="Next source page" disabled={page>=doc.page_count} onClick={()=>changePage(page+1)}><ChevronRight size={17}/></button></div>{tab==='pdf'?<iframe title="Original source PDF" className="source-pdf" src={`${pdfURL(id)}#page=${page}`}/>:source?<pre className="source-page" ref={sourceRef}>{pageContent}</pre>:<Loading/>}<div className="source-footnote"><ShieldCheck size={16}/><p>Exact extracted text with source offsets. Check the PDF for original layout and extraction errors.</p></div>{doc.quality_flags?.length>0&&<details className="extraction-details"><summary>Extraction notes ({doc.quality_flags.length})</summary><ul>{doc.quality_flags.map(f=><li key={f}>{f.replaceAll('_',' ')}</li>)}</ul></details>}</aside></div></div>;
}

function Compare(){const {compares,setCompares}=useDesk();const [data,setData]=useState(null),[error,setError]=useState(null);useEffect(()=>{let active=true;setError(null);setData(null);if(compares.length<2)return;request('/api/compare?'+new URLSearchParams({document_ids:compares.join(',')})).then(d=>active&&setData(d)).catch(e=>active&&setError(e));return()=>{active=false;};},[compares.join(',')]);const sections=[['Facts',['FAC']],['Arguments',['ARG_PETITIONER','ARG_RESPONDENT']],['Court reasoning',['ANALYSIS','RATIO']],['Final order',['RPC']]];return <div className="content comparison-content"><PageIntro eyebrow="READ THE CASES TOGETHER" title="Different cases. Evidence side by side." description="Compare original passages grouped by reviewable role labels. An argument or quoted precedent is not necessarily the court’s own conclusion."/>{compares.length<2?<Empty icon={PanelsTopLeft} title="Choose at least two cases">Use “Compare case” in search or add cases from the source library. <Link to="/library">Browse the collection</Link></Empty>:error?<ErrorNotice error={error}/>:!data?<Loading text="Preparing the source comparison…"/>:<div className="comparison-grid" style={{'--cases':data.cases.length}}>{data.cases.map(({document:doc,roles:group})=><article className="comparison-case" key={doc.id}><div className="comparison-case-header"><div className="flex justify-between items-start gap-2"><MatterTag category={doc.category}/><button className="btn square" aria-label={`Remove ${doc.title} from comparison`} onClick={()=>setCompares(compares.filter(x=>x!==doc.id))}><X size={15}/></button></div><h2>{doc.title}</h2><span className="small-label">{fmtDate(doc.date)}</span><Link to={`/case/${doc.id}`} className="btn text-btn"><BookOpen size={16}/>Read full judgment</Link></div>{sections.map(([label,keys])=>{const list=keys.flatMap(k=>(group[k]||[]).slice(0,keys.length>1?2:3));return <section className="comparison-section" key={label}><h3>{label}</h3>{list.length?list.map(p=><div className="comparison-excerpt" key={passageId(p)}><RoleTag passage={p}/><p>{excerpt(p.text,380)}</p><div className="flex flex-wrap justify-between gap-2"><Link to={`/case/${doc.id}?page=${p.page_number}&passage=${encodeURIComponent(passageId(p))}`} className="btn text-btn">PDF page {p.page_number}</Link><SaveButton passage={p} compact/></div></div>):<p className="comparison-missing">No passage assigned this role. Read the original case for additional evidence.</p>}</section>;})}</article>)}</div>}</div>;}

function Packet(){
  const {workspace,toast,togglePin,packetStore,packetState,sharedDemo}=useDesk();
  const {title,notes}=packetState.draft||{title:workspace.title,notes:workspace.notes||''};
  const status=sharedDemo?packetState.status.replace('Saved on this computer','Saved to shared workspace'):packetState.status;
  const [exporting,setExporting]=useState(false);
  const exportPacket=async format=>{if(!workspace.pins.length){toast('Save a source passage before exporting.');return;}setExporting(true);try{await packetStore.flush();const response=await apiFetch(`/api/export?format=${format}`);if(!response.ok)throw new Error('Research packet export failed.');const url=URL.createObjectURL(await response.blob()),a=document.createElement('a');a.href=url;a.download=`consumer-research-packet.${format}`;a.click();setTimeout(()=>URL.revokeObjectURL(url),30000);toast('Your cited research packet is ready.');}catch(e){toast(e.message);}finally{setExporting(false);}};
  return <div className="content"><PageIntro eyebrow="YOUR SELECTED SOURCE EVIDENCE" title="From research to a record." description="Keep original passages together, write your interpretation and export a packet with source URLs and PDF page references."><div className="flex flex-wrap gap-2"><button className="btn secondary" disabled={exporting} onClick={()=>exportPacket('html')}>Export HTML</button><button className="btn primary" disabled={exporting} onClick={()=>exportPacket('pdf')}><Download size={16}/>Export PDF</button></div></PageIntro><div className="packet-grid"><section><div className="section-heading"><div><h2>Saved evidence</h2><p>{workspace.pins.length} source {workspace.pins.length===1?'passage':'passages'}</p></div><span className="small-label"><Bookmark size={14}/>Citations included</span></div>{workspace.pins.length?workspace.pins.map((p,i)=><article className="packet-card" key={passageId(p)}><div className="packet-reference">SOURCE {String(i+1).padStart(2,'0')}</div><MatterTag category={p.document.category}/><h3>{p.document.title}</h3><SourceMeta document={p.document} page={p.page_number}/><blockquote>{p.text}</blockquote><RoleTag passage={p}/><div className="card-actions"><Link to={`/case/${docId(p)}?page=${p.page_number}&passage=${encodeURIComponent(passageId(p))}`} className="btn text-btn"><BookOpen size={16}/>Check original page</Link><button className="btn icon-label danger" onClick={()=>togglePin(p)}><Trash2 size={15}/>Remove</button></div></article>):<Empty icon={Bookmark} title="Your first source starts the packet">Save a passage from search, the source reader or a case comparison. <Link to="/research">Find evidence</Link></Empty>}</section><aside className="notes-panel"><div className="notes-heading"><NotebookPen size={21}/><h2>Your research notes</h2></div><label htmlFor="packet-title">Packet title</label><input id="packet-title" maxLength={200} disabled={exporting} value={title} onChange={e=>packetStore.edit({title:e.target.value,notes})}/><label htmlFor="packet-notes">Interpretation & questions</label><textarea id="packet-notes" maxLength={100000} disabled={exporting} value={notes} onChange={e=>packetStore.edit({title,notes:e.target.value})} placeholder="What do these sources establish? Which facts differ? What still needs checking?"/><div className="notes-status" role="status"><CheckCheck size={15}/>{status}</div><div className="note-guidance"><p className="eyebrow">MAKE THE RESEARCH YOURS</p><ul><li>Separate facts from arguments and rulings.</li><li>Record differences between the cases.</li><li>Check later treatment and statutory versions.</li></ul></div></aside></div></div>;
}

function Methods(){
  const {stats,sharedDemo,answerPreviewEnabled}=useDesk();
  const [data,setData]=useState(null),[error,setError]=useState(null);
  useEffect(()=>{request('/api/model').then(setData).catch(setError);},[]);
  const m=data?.reports?.v2?.metrics;
  const g=data?.reports?.generative_v3;
  const gate=g?.v6_fresh_gate;
  const parity=g?.llamacpp_parity;
  const train=g?.training;
  const generativeMetrics=[
    ['V6 fresh holdout gate',gate?`${gate.candidate_acceptable} / ${gate.total_questions}`:'17 / 18',gate?`${((gate.candidate_acceptable/gate.total_questions)*100).toFixed(1)}% Acceptable · ${gate.candidate_substantive_acceptable}/${gate.substantive_total} substantive, ${gate.candidate_abstention_acceptable}/${gate.abstention_total} abstentions (vs ${gate.base_acceptable}/${gate.total_questions} untuned 4B)`:'94.4% Acceptable · 14/15 substantive, 3/3 abstentions (vs 3/18 untuned 4B)'],
    ['Hallucination & scope guard',gate?`${gate.candidate_material_unsupported_claims}`:'0',gate?`Material unsupported claims · ${gate.candidate_outside_collection_pass}/${gate.outside_collection_total} out-of-scope rejections · ${gate.candidate_mechanical_pass}/${gate.total_questions} mechanical pass`:'Material unsupported claims · 3/3 out-of-scope rejections · 18/18 mechanical pass'],
    ['Quantized runtime parity',parity?`${parity.dev_route_matches_pytorch_bf16} / ${parity.dev_total}`:'17 / 17',parity?`100% ${parity.runtime} ${parity.quantization} route match vs PyTorch bf16 · ${parity.dev_draft_mean_jaccard_vs_pytorch.toFixed(3)} passage Jaccard`:'100% llama.cpp Q4_K_M route match vs PyTorch bf16 · 0.857 passage Jaccard'],
  ];
  const roleMetrics=[
    ['Development',m?.development?.v2?.macro_f1,'Used for model selection'],
    ['Grouped cross-validation',m?.grouped_cv?.mean_fold_macro_f1?.selected,'Internal judgment-grouped check'],
    ['Reused test · exploratory',m?.reused_test_exploratory?.v2?.macro_f1,'Previously inspected BUILD split'],
  ];
  const housingCount=stats.categories?.housing??18;
  const goodsCount=stats.categories?.goods_warranty??14;
  const insuranceCount=stats.categories?.insurance??20;
  const passageTotal=stats.passages?stats.passages.toLocaleString('en-IN'):'3,360';
  return <div className="content methods-content">
    <PageIntro eyebrow="INSPECT THE SYSTEM, TOO" title="A model that organizes. Sources you can verify." description={answerPreviewEnabled?'The desk combines a fine-tuned Qwen3.5-4B v3 LoRA model for two-stage grounded legal answers, a trained LinearSVC passage-role classifier, and a local MiniLM semantic encoder. Generated interpretations always link back to original pages for review.':'The desk uses a trained passage classifier to organize case documents and a pretrained semantic encoder to find similar passages.'}/>
    {error?<ErrorNotice error={error}/>:!data?<Loading/>:<>
      <div className="metrics-section">
        <p className="eyebrow metrics-eyebrow">GENERATIVE ANSWER ENGINE · QWEN3.5-4B + V3 LORA ({g?.model_alias||'qwen3.5-4b-v3-lora'})</p>
        <div className="metrics-grid">{generativeMetrics.map(([label,value,detail])=><article className="metric-card metric-card-featured" key={label}><span>{label}</span><strong>{value}</strong><p>{detail}</p></article>)}</div>
      </div>
      <div className="metrics-section">
        <p className="eyebrow metrics-eyebrow">PASSAGE STRUCTURE CLASSIFIER · LINEARSVC V2 (13 RHETORICAL ROLES)</p>
        <div className="metrics-grid">{roleMetrics.map(([label,value,detail])=><article className="metric-card" key={label}><span>{label}</span><strong>{value==null?'—':value.toFixed(3)}</strong><p>Macro-F1 <b>·</b> {detail}</p></article>)}</div>
      </div>
      <div className="method-layout">
        <section className="method-body">
          <h2>Two-stage grounded legal answers (Qwen3.5-4B + v3 LoRA)</h2>
          <p>AI answer mode runs a fine-tuned LoRA adapter ({g?.adapter_name||'bharat_legal_v3_lora_f16.gguf'}, 40.5 MiB, {parity?.lora_tensors_loaded??256} tensors) on top of quantized {g?.model_id||'Qwen/Qwen3.5-4B'} ({parity?.quantization||'Q4_K_M'}) through {parity?.runtime||'llama.cpp b12810'} on the server loopback. The adapter uses rank r={train?.lora_rank??16}, α={train?.lora_alpha??32} ({train?`${(train.trainable_parameters/1e6).toFixed(1)}M`:'21.2M'} trainable parameters, 0.50% of 4.23B), trained in bfloat16 on an NVIDIA A100-80GB across {train?.train_examples??90} curated source-disjoint consumer-law examples with Epoch {train?.selected_epoch??4} (step {train?.selected_step??92}) selected strictly on {train?.dev_examples??17} development cases.</p>
          <p>Every question runs two passes on the single loaded model with zero extra RAM: Stage 1 (LoRA scale 1.0) executes a grammar-constrained JSON plan that classifies scope (draft, insufficient_evidence, or outside_collection) and selects exact UTF-8 verified source excerpts; Stage 2 (LoRA scale 0.0) synthesizes readable prose strictly from those selected excerpts, followed by mechanical citation and statutory section-number verification with automatic fallback to verbatim extracts if any check fails.</p>
          <p>On the virgin V6 blinded holdout gate ({gate?.unseen_judgments??6} completely unseen Supreme Court consumer judgments, {gate?.total_questions??18} source-only questions plus {gate?.outside_collection_total??3} separate out-of-scope controls; 36 blinded grades sealed before unmasking), the adapter passed {gate?.passed_checks??7}/{gate?.total_checks??7} gate checks: {gate?.candidate_acceptable??17}/{gate?.total_questions??18} Acceptable ({gate?.candidate_substantive_acceptable??14}/{gate?.substantive_total??15} substantive, {gate?.candidate_abstention_acceptable??3}/{gate?.abstention_total??3} warranted abstentions) compared with {gate?.base_acceptable??3}/{gate?.total_questions??18} ({gate?.base_substantive_acceptable??0}/{gate?.substantive_total??15} substantive) for untuned Qwen3.5-4B, with {gate?.candidate_unacceptable??0} Unacceptable, {gate?.candidate_material_unsupported_claims??0} material unsupported claims, and {gate?.candidate_outside_collection_pass??3}/{gate?.outside_collection_total??3} auxiliary out-of-scope rejections.</p>
          <h2>A focused collection, with visible boundaries</h2>
          <p>The source library contains {stats.judgments} selected Supreme Court judgments ({housingCount} housing and builder disputes, {goodsCount} goods and warranty disputes, and {insuranceCount} insurance disputes) and {stats.statutes} dated statutory acts, totaling {passageTotal} indexed passages. It is intentionally scoped to Indian consumer-dispute and RERA sources; the Constitution of India and other general statutes are not part of this collection.</p>
          <h2>How passage roles are proposed</h2>
          <p>A balanced LinearSVC classifier learns word patterns from the BUILD Indian rhetorical-role dataset. Neighbouring passage text, position and formatting features add context. Light sequence decoding helps organize a document into 13 roles. Human corrections are stored separately from model predictions.</p>
          <div className="role-legend">{Object.entries(roles).map(([k,label])=><span key={k}>{label}</span>)}</div>
          <h2>What the role-classifier results establish</h2>
          <p>Development macro-F1 (0.565) and judgment-grouped cross-validation (0.550) guided the completed role-classifier round. The original test split had already been inspected; its later score (0.650) is an exploratory comparison. These measurements classify supplied BUILD spans and organize passages visually; they are separate from the Qwen3.5-4B v3 LoRA evaluation above.</p>
          <h2>Search methods and scope routing</h2>
          <p>Similar passages encodes your description and source passages with the pretrained all-MiniLM-L6-v2 transformer, running locally through quantized ONNX on the CPU. Longer passages are split into overlapping token windows so their endings remain searchable. Keyword search preserves SQLite FTS5/BM25 for exact legal terms, case names and citations. Unlike standalone similarity search (which always retrieves the nearest passages regardless of topic), AI answer mode uses the fine-tuned v3 LoRA in Stage 1 to detect out-of-scope (outside_collection) and record-dependent (insufficient_evidence) questions before generating an answer.</p>
          <h2>Retrieval has its own checks</h2>
          <p>A frozen set of 30 developer-curated, source-anchored known-target queries was divided into 15 development and 15 evaluation queries. The lexical retrieval check found its target case within the first five distinct cases for 14 of the 15 evaluation queries (93.3% Hit@5), with MRR@5 of 0.822. This small check is not an independent expert relevance assessment; it measures keyword retrieval separately from semantic search and generative answering.</p>
          <h2>Original evidence stays available</h2>
          <p>Every passage retains its original document hash, page number and character offsets. Report headnotes are distinguished from the judgment body. The extracted text can contain PDF artifacts; the original page is available for verification. Missing role assignments do not prove the absence of a legal issue or order.</p>
          <h2>Dated statutory references</h2>
          <p>The Consumer Protection Act 2019 copy is printed as on 1 September 2026. RERA 2016 is an original enactment copy. The Consumer Protection Act 1986 is a historical reference with an unverified consolidation date. Inspect the recorded version and check applicable amendments, commencement and later case treatment.</p>
        </section>
        <aside className="system-panel">
          <ShieldCheck size={25}/>
          <h2>Research, with a review trail.</h2>
          <dl>
            <dt>Frontend</dt><dd>React 19 · Tailwind CSS v4 · Vite</dd>
            <dt>Application API</dt><dd>Node.js · Express · Helmet</dd>
            <dt>Authentication</dt><dd>MongoDB Atlas · bcrypt (cost 12) · HS256 JWT</dd>
            <dt>Research records</dt><dd>MongoDB</dd>
            <dt>Generative AI</dt><dd>Qwen3.5-4B (Q4_K_M) + v3 LoRA · llama.cpp b12810</dd>
            <dt>ML & Retrieval</dt><dd>Python · FastAPI · scikit-learn · ONNX Runtime · SQLite FTS5</dd>
          </dl>
          <p>{sharedDemo?'Saved passages, notes and label reviews are stored on the project server in a shared workspace for authorised accounts.':'Saved passages, notes and label reviews stay on this computer. The local demo has one shared workspace.'}</p>
          <p>V6 fresh holdout gate (17/18 Acceptable, 7/7 checks) and quantized llama.cpp parity verified; deployment sign-off recorded by {gate?.reviewer||'Arjun K'} ({gate?.review_date||'2026-12-09'}). Independent third-party legal expert review and formal user studies remain future validation work.</p>
        </aside>
      </div>
    </>}
  </div>;
}

createRoot(document.getElementById('root')).render(<BrowserRouter><App/></BrowserRouter>);
