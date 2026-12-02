import React,{useEffect,useMemo,useState} from 'react';
import './qa.css';

const conditionLabels={image_only:'Image only',image_and_graph:'Image + manual graph',image_graph:'Image + manual graph',graph_only:'Manual graph only'};
const conditionColours={image_only:'#ff7f0e',image_and_graph:'#1f77b4',image_graph:'#1f77b4',graph_only:'#2ca02c'};
const relationStyle={direct_access:{color:'#c026d3',dash:null,label:'direct access'},connected_by_door:{color:'#c026d3',dash:null,label:'door'},open_connected:{color:'#f97316',dash:'8 5',label:'open access'},adjacent_to:{color:'#2563eb',dash:'2 6',label:'adjacent'},uncertain:{color:'#64748b',dash:'8 4 2 4',label:'uncertain'}};
const answerText=value=>Array.isArray(value)?value.join(', '):value==null?'Invalid output':String(value);
const isCorrect=(answer,gold)=>Boolean(answer?.valid)&&String(answer.prediction).trim().toLowerCase()===String(gold).trim().toLowerCase();

function GraphOverlay({annotation,question,imageUrl}){
  const [showAll,setShowAll]=useState(true);
  const width=annotation.image.width,height=annotation.image.height;
  const supported=new Set(question.supporting_node_ids||[]),edgeIds=new Set(question.supporting_edge_ids||[]);
  const edgeId=edge=>`${[edge.a,edge.b].sort().join('--')}:${edge.relation}`;
  return <section className="qa-plan"><div className="qa-plan-title"><div><p>Manual graph overlay</p><small>Gold graph; purple = direct access, blue = adjacency</small></div><label><input type="checkbox" checked={showAll} onChange={event=>setShowAll(event.target.checked)}/> Show all graph relations</label></div><svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`Floor plan ${annotation.plan_id} with manual graph`}>
    <image href={imageUrl} width={width} height={height}/>
    {annotation.edges.map((edge,index)=>{const a=annotation.nodes.find(node=>node.id===edge.a),b=annotation.nodes.find(node=>node.id===edge.b);if(!a||!b)return null;const style=relationStyle[edge.relation]||relationStyle.uncertain,highlight=edgeIds.has(edgeId(edge));if(!showAll&&!highlight)return null;return <g key={index}><line x1={a.x*width} y1={a.y*height} x2={b.x*width} y2={b.y*height} stroke={style.color} strokeWidth={highlight?7:3} strokeDasharray={style.dash||undefined} opacity={highlight?1:.6}/><title>{`${a.label} ↔ ${b.label}: ${style.label}`}</title></g>;})}
    {annotation.nodes.map(node=>{const selected=supported.has(node.id);return <g key={node.id}><circle cx={node.x*width} cy={node.y*height} r={selected?13:9} fill={selected?'#f59e0b':'#0f766e'} stroke="white" strokeWidth="3"/><text x={node.x*width} y={node.y*height-16} textAnchor="middle" className="qa-node-label">{node.label}</text><title>{`${node.label}: ${node.type}`}</title></g>;})}
  </svg></section>;
}

function AnswerCard({name,answer,gold}){
  const correct=isCorrect(answer,gold);
  const evidence=answer?.evidence;
  const readableEvidence=answer?.evidence_display||evidence;
  const visualEvidence=Array.isArray(evidence);
  return <article className={`qa-answer ${correct?'correct':'incorrect'}`}><p>{name}</p><strong>{answerText(answer?.prediction)}</strong><span>{correct?'✓ Correct':answer?.valid?'✕ Incorrect':'✕ Invalid output'}</span>{answer?.score_only?<small className="qa-answer-note">Evaluator score only — raw output, citations, and reasoning were not downloaded.</small>:<>{answer?.reasoning&&<div className="qa-model-reasoning"><b>Model reasoning</b><span>{answer.reasoning}</span></div>}{evidence&&<div className="qa-model-evidence"><b>{visualEvidence?'Model visual evidence':'Model citations'}</b>{visualEvidence?<span>{evidence.join(' ')}</span>:<span>Rooms: {readableEvidence.node_ids?.length?readableEvidence.node_ids.join(', '):'None'}<br/>Relations: {readableEvidence.edge_ids?.length?readableEvidence.edge_ids.join(', '):'None'}</span>}</div>}{answer?.evidence_valid===false&&<small className="qa-answer-note">Citation validation: {answer.evidence_errors?.join(', ')||'invalid citation'}</small>}<details><summary>Raw model output</summary><pre>{answer?.raw_output||'No answer record found.'}</pre></details></>}</article>;
}

function Diagnostics({dataset}){
  const report=useMemo(()=>{
    const questions=dataset.questions||[],conditions=dataset.conditions||[];
    const perCondition=conditions.map(condition=>{
      const answers=dataset.answers[condition]||{};
      const correct=questions.filter(question=>isCorrect(answers[question.question_id],question.gold_answer)).length;
      const invalid=questions.filter(question=>!answers[question.question_id]?.valid).length;
      return {condition,correct,incorrect:questions.length-correct,invalid,accuracy:questions.length?correct/questions.length:0};
    });
    const categories=[...new Set(questions.map(question=>question.category))].sort().map(category=>({
      category,
      values:conditions.map(condition=>{
        const rows=questions.filter(question=>question.category===category),answers=dataset.answers[condition]||{};
        const correct=rows.filter(question=>isCorrect(answers[question.question_id],question.gold_answer)).length;
        return {correct,total:rows.length};
      }),
    }));
    const imageKey=conditions.includes('image_only')?'image_only':null;
    const graphKey=conditions.includes('image_graph')?'image_graph':conditions.includes('image_and_graph')?'image_and_graph':null;
    const paired=imageKey&&graphKey?questions.reduce((result,question)=>{
      const imageCorrect=isCorrect(dataset.answers[imageKey]?.[question.question_id],question.gold_answer);
      const graphCorrect=isCorrect(dataset.answers[graphKey]?.[question.question_id],question.gold_answer);
      if(!imageCorrect&&graphCorrect)result.fixes+=1;
      else if(imageCorrect&&!graphCorrect)result.harms+=1;
      else if(!imageCorrect&&!graphCorrect)result.bothWrong+=1;
      return result;
    },{fixes:0,harms:0,bothWrong:0}):null;
    return {perCondition,categories,paired};
  },[dataset]);
  return <section className="qa-diagnostics" aria-label="Error diagnosis summary"><div className="qa-diagnostics-head"><div><p className="qa-kicker">RUN DIAGNOSIS</p><h2>Where does the model fail?</h2></div><span>Exact match · {dataset.questions.length} questions</span></div><div className="qa-metric-grid">{report.perCondition.map(row=><article className="qa-metric-card" key={row.condition} style={{'--condition-colour':conditionColours[row.condition]||'#64748b'}}><p>{conditionLabels[row.condition]||row.condition}</p><strong>{(100*row.accuracy).toFixed(0)}%</strong><span>{row.correct} correct · {row.incorrect} errors · {row.invalid} invalid</span></article>)}</div>{report.paired&&<div className="qa-pair-summary"><strong>Does the manual graph help?</strong><span className="qa-fix">{report.paired.fixes} fixes</span><span className="qa-harm">{report.paired.harms} regressions</span><span>{report.paired.bothWrong} remain wrong in both conditions</span></div>}<div className="qa-category-table"><h3>Accuracy by error type</h3><div className="qa-table-scroll"><table><thead><tr><th>Question category</th>{report.perCondition.map(row=><th key={row.condition}><i style={{background:conditionColours[row.condition]||'#64748b'}}/>{conditionLabels[row.condition]||row.condition}</th>)}</tr></thead><tbody>{report.categories.map(row=><tr key={row.category}><th>{row.category.replaceAll('_',' ')}</th>{row.values.map((value,index)=><td key={report.perCondition[index].condition}>{value.correct}/{value.total} <small>({value.total?Math.round(100*value.correct/value.total):0}%)</small></td>)}</tr>)}</tbody></table></div></div></section>;
}

export default function QaDashboard(){
  const [data,setData]=useState(null),[error,setError]=useState(''),[datasetId,setDatasetId]=useState('manual20_v1'),[planId,setPlanId]=useState(''),[questionId,setQuestionId]=useState(''),[onlyInteresting,setOnlyInteresting]=useState(false);
  useEffect(()=>{fetch('/api/qa/data').then(async response=>{const body=await response.json();if(!response.ok)throw Error(body.error||'Could not load QA data');setData(body);const preferred=body.datasets.manual20_v3_lora?'manual20_v3_lora':body.datasets.manual20_v3_prompt?'manual20_v3_prompt':body.datasets.manual20_v2_evidence?'manual20_v2_evidence':body.datasets.manual20_v2_condition_specific_v1?'manual20_v2_condition_specific_v1':body.datasets.manual20_v2_evidence_aliases_v2?'manual20_v2_evidence_aliases_v2':Object.keys(body.datasets)[0];setDatasetId(preferred);const first=body.annotations[0]?.plan_id;setPlanId(first);setQuestionId(body.datasets[preferred].questions.find(question=>question.plan_id===first)?.question_id||'');}).catch(issue=>setError(issue.message));},[]);
  const dataset=data?.datasets[datasetId];
  const annotation=data?.annotations.find(item=>item.plan_id===planId);
  const planQuestions=useMemo(()=>{let rows=(dataset?.questions||[]).filter(question=>question.plan_id===planId);if(onlyInteresting&&dataset){rows=rows.filter(question=>dataset.conditions.some(condition=>{const answer=dataset.answers[condition]?.[question.question_id];return !answer?.valid||String(answer.prediction).toLowerCase()!==String(question.gold_answer).toLowerCase();}));}return rows;},[dataset,planId,onlyInteresting]);
  useEffect(()=>{if(planQuestions.length&&!planQuestions.some(question=>question.question_id===questionId))setQuestionId(planQuestions[0].question_id);},[planQuestions,questionId]);
  const question=dataset?.questions.find(item=>item.question_id===questionId);
  const answers=dataset?.answers;
  if(error)return <main className="qa-dashboard"><p className="qa-error">{error}</p></main>;
  if(!data||!dataset||!annotation||!question)return <main className="qa-dashboard"><p>Loading Manual20 QA records…</p></main>;
  const imageUrl=`/api/evaluation/image?name=${encodeURIComponent(annotation.imageName)}`;
  return <main className="qa-dashboard"><header><div><p className="qa-kicker">MANUAL20 · QA ERROR REVIEW</p><h1>Image, graph, and answer comparison</h1><span>Manual graph is gold/oracle context, not an extracted graph prediction.</span></div><a href="/?mode=evaluate">Graph extraction review ↗</a></header>
    <section className="qa-controls"><label>Evaluation set<select value={datasetId} onChange={event=>{const id=event.target.value;setDatasetId(id);const first=data.annotations[0]?.plan_id;setPlanId(first);setQuestionId(data.datasets[id].questions.find(question=>question.plan_id===first)?.question_id||'');}}>{Object.entries(data.datasets).map(([id,item])=><option key={id} value={id}>{item.title}</option>)}</select></label><label>Floor plan<select value={planId} onChange={event=>setPlanId(event.target.value)}>{data.annotations.map(item=><option key={item.plan_id} value={item.plan_id}>{item.plan_id}</option>)}</select></label><label>Question<select value={questionId} onChange={event=>setQuestionId(event.target.value)}>{planQuestions.map(item=><option key={item.question_id} value={item.question_id}>{item.question_id} · {item.difficulty} · {item.category}</option>)}</select></label><label className="qa-checkbox"><input type="checkbox" checked={onlyInteresting} onChange={event=>setOnlyInteresting(event.target.checked)}/> Only errors / disagreements</label></section>
    <p className="qa-dataset-note">{dataset.description}</p>
    <Diagnostics dataset={dataset}/>
    <section className="qa-question"><div><p>{question.question_id} · {question.difficulty} · {question.category}</p><h2>{question.question}</h2></div><div className="qa-gold"><span>Gold answer</span><strong>{question.gold_answer}</strong><small>{question.answer_format}</small></div></section>
    <div className="qa-layout"><GraphOverlay annotation={annotation} question={question} imageUrl={imageUrl}/><section className="qa-answers"><h2>Condition answers</h2>{dataset.conditions.map(key=><AnswerCard key={key} name={conditionLabels[key]} answer={answers[key]?.[question.question_id]} gold={question.gold_answer}/>)}</section></div>
    <section className="qa-evidence"><h2>Gold supporting evidence</h2><div><strong>Rooms:</strong> {question.supporting_node_ids.length?question.supporting_node_ids.map(id=>annotation.nodes.find(node=>node.id===id)?.label||id).join(', '):'Not required for this question.'}</div><div><strong>Relations:</strong> {question.supporting_edge_ids.length?question.supporting_edge_ids.join(', '):'Not required for this question.'}</div><div><strong>Path:</strong> {question.supporting_path_ids.length?question.supporting_path_ids.map(id=>annotation.nodes.find(node=>node.id===id)?.label||id).join(' → '):'Not required for this question.'}</div></section>
  </main>;
}
