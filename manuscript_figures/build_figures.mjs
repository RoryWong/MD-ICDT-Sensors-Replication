import path from 'node:path';
import fs from 'node:fs/promises';
import {fileURLToPath,pathToFileURL} from 'node:url';

const lib=process.env.ARTIFACT_TOOL_MODULE
  ? path.resolve(process.env.ARTIFACT_TOOL_MODULE)
  : path.resolve(path.dirname(process.execPath),'../node_modules/@oai/artifact-tool/dist/artifact_tool.mjs');
const {Presentation,PresentationFile}=await import(pathToFileURL(lib).href);
const work=path.dirname(fileURLToPath(import.meta.url));
const deck=Presentation.create({slideSize:{width:1120,height:700}});
const c={ink:'#132B3A',edge:'#416073',line:'#2B4A5E',gray:'#F4F7F8',blue:'#EAF3F8',green:'#EDF5F0',cream:'#F9F1E5',white:'#FFFFFF',light:'#ADBFCA'};
function shape(s,name,x,y,w,h,fill='none',edge='none',kind='rect',weight=0){
  return s.shapes.add({name,geometry:kind,position:{left:x,top:y,width:w,height:h},fill,line:{fill:edge,width:weight,style:'solid'}});
}
function type(sh,txt,size,opts={}){
  sh.text=txt;
  sh.text.style={typeface:'Arial',fontSize:`${Math.round(size * 1.5) / 2}pt`,color:opts.color??c.ink,bold:opts.bold??false,
    alignment:opts.align??'center',verticalAlignment:'middle',wrap:false,
    insets:{left:7,right:7,top:2,bottom:2}};
  return sh;
}
function box(s,txt,x,y,w,h,fill=c.blue,size=26,kind='rect'){
  return type(shape(s,txt.replaceAll('\n',' '),x,y,w,h,fill,c.edge,kind,2),txt,size);
}
function text(s,txt,x,y,w,h,size=23,opts={}){
  return type(shape(s,txt.replaceAll('\n',' '),x,y,w,h,'none','none','textbox'),txt,size,opts);
}
let point=0;
function port(s,x,y){return shape(s,'Connector anchor '+(++point),x-.2,y-.2,.4,.4);}
function dot(s,name,x,y,r=4){return shape(s,name,x-r,y-r,2*r,2*r,c.line,c.line,'ellipse',0);}
function link(s,a,b,from='right',to='left',{arrow=true,dashed=false,color=c.line,width=3.0}={}){
  const line=s.shapes.connect(a,b,{kind:'straight',fromSide:from,toSide:to,
    line:{fill:color,width,style:dashed?'dash':'solid'},
    ...(arrow?{tail:{type:'triangle',length:'lg',width:'lg'}}:{})});
  line.name=a.name+' → '+b.name; line.bringToFront(); return line;
}
function segment(s,x0,y0,x1,y1,opts={}){
  return link(s,port(s,x0,y0),port(s,x1,y1),'right','left',opts);
}
function chart(){
  const s=deck.slides.add();
  s.background.fill=c.white;
  return s;
}

{
  const s=chart();
  text(s,'Vessel and candidate links',44,24,350,38,24,{bold:true,align:'left'});
  const ship=box(s,'Route and sea state',52,80,286,83,c.gray);
  const model=box(s,'Propagation models\nand link disturbances',417,80,286,83,c.blue);
  const truth=box(s,'True candidate link states',782,80,286,83,c.blue,22);
  link(s,ship,model);link(s,model,truth);

  text(s,'Terminal decision',44,218,250,39,24,{bold:true,align:'left'});
  const intent=box(s,'Current service intent',52,272,286,88,c.green,23);
  const policy=box(s,'MD-ICDT policy',417,272,286,88,c.green);
  const obs=box(s,'Queue measurements\nDeliver due snapshots',782,272,236,88,c.blue,18);
  segment(s,900,163,900,272);
  link(s,obs,policy,'left','right');
  link(s,intent,policy);

  text(s,'Execution and feedback',44,432,322,39,24,{bold:true,align:'left'});
  const hist=box(s,'Update history and\nreturn-to-go',52,491,286,94,c.green,24);
  const actual=box(s,'Record service and expense\nReturn reward feedback',417,491,286,94,c.cream,21);
  const exec=box(s,'Handover executor\nCheck request and update\nconnection state',782,491,286,94,c.blue,19);
  segment(s,1035,163,1035,491);
  segment(s,650,360,848,491);
  text(s,'Link request',565,411,150,34,19);
  link(s,exec,actual,'left','right');link(s,actual,hist,'left','right');
  segment(s,338,491,460,360,{dashed:true,color:'#4B6778'});
  text(s,'Next decision',249,404,150,31,19);
  text(s,'Measurements follow the sampling schedule.\nThe terminal reads delivered observations at each decision.',119,609,882,68,21);
}
{
  const s=chart();
  text(s,'Terminal inputs',30,32,220,41,24,{bold:true,align:'left'});
  text(s,'Encoding and fusion',285,32,255,41,24,{bold:true,align:'left'});
  text(s,'Prediction and selection',820,32,280,41,22,{bold:true,align:'left'});
  const intent=box(s,'Service intent\nembedding',301,83,223,65,c.green,22);
  const ret=box(s,'Normalized return-to-go',825,90,258,58,c.cream,22);
  const global=box(s,'Global state and\nprevious reward\n60 steps',36,190,210,90,c.gray,23);
  const trans=box(s,'Causal Transformer',301,190,223,90,c.blue,24);
  const history=box(s,'Candidate link history\n60 steps × 16 features',36,337,210,90,c.gray,19);
  const gru=box(s,'Shared GRU',301,337,223,90,c.blue,25);
  const current=box(s,'Current candidate\nfeatures (21)',36,484,210,90,c.gray,24);
  const mlp=box(s,'Shared MLP',301,484,223,90,c.blue,25);
  const fuse=box(s,'Per-candidate\nfusion',601,337,164,90,c.green,24);
  const actor=box(s,'Return modulation\nand action scoring',825,190,258,90,c.green,24);
  const choice=box(s,'Normal path\nRequest highest-scoring\nadmissible link',825,337,258,90,c.green,19);
  const mask=box(s,'Observation-side mask',825,469,258,58,c.gray,23);
  const outcome=box(s,'Outcome head\n4 horizons × 12 outputs',825,565,258,90,c.cream,21);
  link(s,global,trans);link(s,intent,trans,'bottom','top');
  link(s,history,gru);link(s,current,mlp);
  link(s,intent,fuse,'right','top',{width:2.6});
  link(s,trans,port(s,601,355),'right','left');
  link(s,gru,fuse);
  link(s,mlp,port(s,601,409),'right','left');
  link(s,fuse,actor,'right','left');
  link(s,ret,actor,'bottom','top');link(s,actor,choice,'bottom','top');
  link(s,mask,choice,'top','bottom');
  link(s,fuse,outcome,'bottom','left');
}

{
  const s=chart();
  text(s,'Shared anchor',21,90,185,40,24,{bold:true});
  text(s,'First request',251,90,140,40,20,{bold:true});
  text(s,'Shared frozen continuation policy',399,90,344,40,20,{bold:true});
  text(s,'Per-candidate utility',724,90,194,40,16,{bold:true});
  text(s,'Preference\nsupervision',929,82,180,55,18,{bold:true});
  const initial=box(s,'Environment and\npolicy snapshot',22,319,178,88,c.green,19);
  const fork=dot(s,'Branch point',224,363);
  link(s,initial,fork,'right','left',{arrow:false});
  const horizon=[['30 s',426],['60 s',495],['180 s',588],['300 s',684]];
  for(const [label,x] of horizon){
    text(s,label,x-45,137,90,34,22,{bold:true});
    segment(s,x,191,x,541,{arrow:false,dashed:true,color:c.light,width:1.6});
  }
  const merge=dot(s,'Candidate utilities',914,363);
  for(const [i,name] of ['LTE','LEO','GEO','LoRa','VHF'].entries()){
    const y=193+75*i;
    const candidate=box(s,name,258,y,125,40,c.gray,24);
    const utility=box(s,name+' utility',750,y,130,40,c.cream,21);
    link(s,fork,candidate,'right','left',{arrow:false,width:2.3});
    link(s,candidate,utility,'right','left',{width:2.8});
    link(s,utility,merge,'right','left',{arrow:false,width:1.9});
    for(const [label,x] of horizon) dot(s,name+' '+label,x,y+20,4.1).bringToFront();
  }
  const pref=box(s,'Preference\ndistribution\nover the mask',944,321,158,84,c.green,20);
  const loss=box(s,'Weighted\ncross-entropy\nwith action-head\ndistribution',944,476,158,95,c.green,15);
  link(s,merge,pref);link(s,pref,loss,'bottom','top');
  text(s,'Standardize returns and combine the four prefixes with horizon weights.',223,573,669,34,19,{align:'left'});
  text(s,'Preference loss uses anchors with at least two admissible candidates.',223,613,669,34,19,{align:'left'});
}
{
  const s=chart();
  const init=box(s,'Initialize history and return-to-go',324,18,400,57,c.gray,22);
  const score=box(s,'Read delivered observations and intent\nCompute scores, checks, and mask',324,104,400,69,c.blue,20);
  const valid=box(s,'Finite scores and\nchecks, and a\nnonempty mask?',358,199,332,108,c.white,17,'diamond');
  const choose=box(s,'Choose highest-scoring admissible link',324,335,400,54,c.green,21);
  const other=box(s,'Use fallback in Algorithm 2\nEmpty mask: request TOPSIS link',780,210,316,86,c.cream,18);
  const act=box(s,'Executor checks the request\nand records service',324,415,400,55,c.blue,21);
  const update=box(s,'Update history and return-to-go',324,498,400,55,c.green,22);
  const end=box(s,'Episode ended?',393,580,262,104,c.white,18,'diamond');
  const log=box(s,'Return episode record',799,604,264,55,c.gray,24);
  link(s,init,score,'bottom','top');
  link(s,score,valid,'bottom','top');
  link(s,valid,choose,'bottom','top');
  text(s,'Yes',529,302,72,26,17,{bold:true});
  link(s,valid,other);
  text(s,'No',710,218,50,32,20,{bold:true});
  link(s,choose,act,'bottom','top');
  link(s,other,act,'bottom','right');
  link(s,act,update,'bottom','top');
  link(s,update,end,'bottom','top');
  link(s,end,log);
  text(s,'Yes',685,598,70,28,17,{bold:true});
  const lower=port(s,103,632), upper=port(s,103,138);
  const route={arrow:false,color:'#5B7483',width:2.7};
  link(s,end,lower,'left','right',route);
  link(s,lower,upper,'top','bottom',route);
  link(s,upper,score,'right','left',{color:'#5B7483',width:2.7});
  text(s,'No: next decision',177,590,225,36,20,{align:'left'});
}

const tables = JSON.parse(await fs.readFile(path.join(work, 'plot-data.json'), 'utf8'));
const mainMethods = ['TOPSIS', 'Vanilla-DQN', 'Vanilla-DT', 'RG-MD-ICDT'];
const methodLabels = ['TOPSIS', 'DQN', 'DT', 'MD-ICDT'];
const ink = '#17232B', grid = '#DFE6E8', zero = '#76858B';
const ochre = '#9E7147', blue = '#456E98', slate = '#777C8B', green = '#367967';
const methodColors = [ochre, blue, slate, green];
const pairedSeeds = [0, 7, 42, 101, 202];
const outcome = (number, panel, metric, statistic) => tables[number].filter(row =>
  row.panel === panel && (!metric || row.metric === metric) && (!statistic || row.statistic === statistic));
const byMethod = (rows, method) => rows.find(row => row.method === method);
const signed = (v, digits = 2) => (v < 0 ? '−' : '+') + Math.abs(v).toFixed(digits);
const fmt = v => String(v).replace('-', '−');

function label(slide, title, x, y, width, height, options = {}) {
  const {size = 21, color = ink, bold = false, align = 'center'} = options;
  return type(shape(slide, title.replaceAll('\n', ' '), x, y, width, height, 'none', 'none', 'textbox'),
    title, size, {color, bold, align});
}
function rule(slide, name, x1, y1, x2, y2, color = grid, width = 1.25) {
  if (x1 === x2) return shape(slide, name, x1 - width / 2, Math.min(y1, y2), width, Math.abs(y2 - y1), color);
  if (y1 === y2) return shape(slide, name, Math.min(x1, x2), y1 - width / 2, Math.abs(x2 - x1), width, color);
  return segment(slide, x1, y1, x2, y2, {arrow: false, color, width});
}
function marker(slide, name, x, y, color, size = 12, {open = false, square = false} = {}) {
  return shape(slide, name, x - size / 2, y - size / 2, size, size,
    open ? '#FFFFFF' : color, color, square ? 'rect' : 'ellipse', open ? 1.8 : 0.5);
}
function bar(slide, name, x, y, width, height, fill, stroke = 'none') {
  return shape(slide, name, x, y, width, Math.max(height, 0.5), fill, stroke, 'rect', stroke === 'none' ? 0 : 1.8);
}
function title(slide, letter, name, x, y, width) {
  label(slide, `(${letter})`, x, y, 57, 34, {bold: true, size: 21, align: 'left'});
  label(slide, name, x + 40, y, width - 40, 34, {bold: true, size: 22, align: 'left'});
}
function axes(slide, area, xRange, yRange, xticks, yticks, options = {}) {
  const {x, y, w, h} = area;
  const X = v => x + ((v - xRange[0]) / (xRange[1] - xRange[0])) * w;
  const Y = v => y + h - ((v - yRange[0]) / (yRange[1] - yRange[0])) * h;
  for (const v of xticks) {
    if (options.xgrid) rule(slide, `Vertical grid ${v}`, X(v), y, X(v), y + h);
    rule(slide, `X tick ${v}`, X(v), y + h, X(v), y + h + 5, ink);
    label(slide, fmt(v), X(v) - 39, y + h + 6, 78, 31, {size: 18});
  }
  for (const v of yticks) {
    rule(slide, `Horizontal grid ${v}`, x, Y(v), x + w, Y(v));
    label(slide, fmt(v), x - 69, Y(v) - 14, 65, 28, {size: 18, align: 'right'});
  }
  rule(slide, 'Horizontal axis', x, y + h, x + w, y + h, ink, 1.6);
  rule(slide, 'Vertical axis', x, y, x, y + h, ink, 1.6);
  if (options.xdesc) label(slide, options.xdesc, x - 22, y + h + 34, w + 44, 35, {size: 20});
  return {X, Y};
}
function horizontalCI(slide, tag, a, b, y, color) {
  rule(slide, `${tag}: confidence interval`, a, y, b, y, color, 3);
  for (const x of [a, b]) rule(slide, `${tag}: interval cap`, x, y - 6, x, y + 6, color, 2);
}
function forest(slide, area, rows, names, colors, ranges, ticks, xdesc, annotate = 0, nameWidth = 145, annotationBackground = false) {
  const {X} = axes(slide, area, ranges, [0, rows.length], ticks, [], {xgrid: true, xdesc});
  rule(slide, 'Zero difference', X(0), area.y, X(0), area.y + area.h, zero, 1.6);
  rows.forEach((row, i) => {
    const y = area.y + area.h * (i + 0.50) / rows.length - (annotate ? 10 : 0);
    if (names[i]) label(slide, names[i], area.x - nameWidth - 4, y - 23, nameWidth, 46, {size: 19, align: 'right'});
    const name = names[i] || row.method;
    horizontalCI(slide, name, X(+row.ci_low), X(+row.ci_high), y, colors[i]);
    marker(slide, `${name}: ${row.value}`, X(+row.value), y, colors[i]);
    if (annotate) {
      if (annotationBackground) {
        shape(slide, 'White backing for interval label', area.x + 69, y + 12, area.w - 75, 29, '#FFFFFF');
      }
      const text = `${signed(+row.value, annotate)}  [${fmt((+row.ci_low).toFixed(annotate))}, ${fmt((+row.ci_high).toFixed(annotate))}]`;
      label(slide, text, area.x + 6, y + 12, area.w - 12, 30, {size: 17, align: 'right', color: '#485A63'});
    }
  });
}

const propertyNotes = [
  'Figure 1. Editable source for the observation, decision, and handover loop in the manuscript.',
  'Figure 2. Editable source for the global and candidate history encoders, action head, and outcome head.',
  'Figure 3. Editable source for same-anchor candidate rollouts and the four rollout prefixes. Horizontal spacing is schematic.',
  'Figure 4. Editable source for online selection and the fallback conditions in Algorithm 2.',
];
for (const [i, slide] of deck.slides.items.entries()) slide.speakerNotes.text = propertyNotes[i];

{
  const s = chart();
  title(s, 'a', 'Paired composite score differences', 35, 29, 532);
  title(s, 'b', 'Service satisfaction and expense', 589, 29, 503);
  title(s, 'c', 'Physical outage time (%)', 35, 361, 500);
  title(s, 'd', 'Handovers (count per episode)', 589, 361, 503);
  forest(s, {x: 165, y: 77, w: 374, h: 198}, outcome(5, 'a'), mainMethods.slice(0, 3),
    methodColors.slice(0, 3), [-0.3, 3.8], [0, 1, 2, 3], 'MD-ICDT minus comparator (points)', 2, 135);
  const spending = outcome(5, 'b', 'expense_per_episode');
  const qos = outcome(5, 'b', 'qos_satisfaction_pct');
  const {X, Y} = axes(s, {x: 674, y: 93, w: 390, h: 181}, [3.5, 9.3], [54, 83],
    [4, 5, 6, 7, 8, 9], [55, 60, 65, 70, 75, 80], {xgrid: true, xdesc: 'Expense (units/episode)'});
  label(s, 'Service satisfaction (%)', 670, 61, 330, 29, {size: 17, align: 'left'});
  const offsets = [[-84, 5], [13, -4], [13, 1], [12, -33]];
  mainMethods.forEach((method, i) => {
    const spend = byMethod(spending, method), q = byMethod(qos, method);
    const x = X(+spend.value), y = Y(+q.value), name = methodLabels[i], color = methodColors[i];
    horizontalCI(s, name, X(+spend.ci_low), X(+spend.ci_high), y, color);
    rule(s, `${name}: satisfaction CI`, x, Y(+q.ci_low), x, Y(+q.ci_high), color, 2.4);
    for (const cy of [Y(+q.ci_low), Y(+q.ci_high)]) rule(s, `${name}: satisfaction CI cap`, x - 5, cy, x + 5, cy, color, 2);
    marker(s, name, x, y, color);
    label(s, name, x + offsets[i][0], y + offsets[i][1], 100, 27, {color, size: 17, align: 'left'});
  });
  const outage = axes(s, {x: 116, y: 411, w: 429, h: 200}, [-0.5, 3.5], [0, 10], [], [0, 2, 4, 6, 8, 10]);
  const handover = axes(s, {x: 670, y: 411, w: 404, h: 200}, [-0.5, 3.5], [0, 165], [], [0, 40, 80, 120, 160]);
  for (const [panel, metric, scale, offset, width, completed] of [
    ['c', 'physical_outage_pct', outage, 0, 56, false], ['d', 'requested_switches', handover, -0.16, 26, false],
    ['d', 'completed_handovers', handover, 0.16, 26, true],
  ]) {
    const means = outcome(5, panel, metric, 'method_mean'), seedRows = outcome(5, panel, metric, 'seed_mean');
    mainMethods.forEach((method, i) => {
      const mean = +byMethod(means, method).value, color = methodColors[i], x = scale.X(i + offset);
      const name = `${methodLabels[i]} ${metric}: ${mean}`;
      bar(s, name, x - width / 2, scale.Y(mean), width, scale.Y(0) - scale.Y(mean), completed ? '#FFFFFF' : color, completed ? color : 'none');
      const samples = seedRows.filter(row => row.method === method).sort((a, b) => +a.seed - +b.seed);
      samples.forEach((row, j) => {
        const dx = samples.length === 1 ? 0 : (j - 2) * (panel === 'c' ? 4.6 : 3.3);
        marker(s, `${name}; seed ${row.seed}: ${row.value}`, x + dx, scale.Y(+row.value), color, 9, {open: true});
      });
      if (panel === 'c') {
        const top = Math.max(mean, ...samples.map(row => +row.value));
        label(s, mean.toFixed(2), x - 49, scale.Y(top) - 32, 98, 29, {size: 18});
      }
    });
  }
  for (const scale of [outage, handover]) methodLabels.forEach((name, i) => label(s, name, scale.X(i) - 49, 616, 98, 31, {size: 18}));
  bar(s, 'Requested legend', 845, 407, 19, 11, slate);
  label(s, 'Requested', 866, 399, 109, 26, {size: 16, align: 'left'});
  bar(s, 'Completed legend', 965, 407, 19, 11, '#FFFFFF', slate);
  label(s, 'Completed', 986, 399, 118, 26, {size: 16, align: 'left'});
  s.speakerNotes.text = 'Figure 5. Editable chart elements. Points, bars, intervals, and text are native PowerPoint shapes. Numerical source: Figure 5 plotting CSV in the archived dual-link evaluation results (Group A).';
}

{
  const s = chart();
  const definitions = [
    ['a', 'Composite score', [0, 2.65], [0, 1, 2], 'Difference (points)'],
    ['b', 'Service satisfaction', [-2.8, 23.7], [0, 5, 10, 15, 20], 'Difference (percentage points)'],
    ['c', 'Physical outage time', [-3.35, 0.75], [-3, -2, -1, 0], 'Difference (percentage points)'],
  ];
  const names = ['No D2 preference loss', 'No explicit intent', 'With risk gate'];
  definitions.forEach(([panel, name, range, ticks, unit], i) => {
    const x = 216 + i * 300;
    title(s, panel, name, x - 16, 146, 291);
    forest(s, {x, y: 197, w: 253, h: 265}, outcome(6, panel), i === 0 ? names : ['', '', ''],
      [blue, ochre, slate], range, ticks, unit, 0, 193);
  });
  s.speakerNotes.text = 'Figure 6. Full model minus each variant. Native PowerPoint chart elements. Numerical source: Figure 6 plotting CSV from the Group A ablations and risk-gate comparison.';
}

{
  const s = chart();
  const names = ['300 s single-horizon\nsoft target', 'Multi-horizon\nhard label'];
  title(s, 'a', 'Paired composite score differences', 35, 121, 545);
  title(s, 'b', 'Differences by paired training seed', 578, 121, 502);
  label(s, 'Score difference (points)', 641, 153, 370, 26, {size: 17, align: 'left'});
  forest(s, {x: 225, y: 181, w: 317, h: 270}, outcome(7, 'a'), names, [blue, ochre], [-0.38, 0.45],
    [-0.3, -0.15, 0, 0.15, 0.3], 'Score difference (points)', 3, 187, true);
  const {X, Y} = axes(s, {x: 647, y: 181, w: 423, h: 270}, [-0.45, 4.45], [-0.52, 0.64], [], [-0.4, -0.2, 0, 0.2, 0.4, 0.6]);
  rule(s, 'Zero difference', X(-0.45), Y(0), X(4.45), Y(0), zero, 1.7);
  const methods = ['RG-single-soft', 'RG-multi-hard'];
  for (const [m, method] of methods.entries()) {
    const color = m === 0 ? blue : ochre;
    const rows = outcome(7, 'b').filter(row => row.method === method);
    pairedSeeds.forEach((seed, i) => {
      const row = rows.find(item => +item.seed === seed);
      marker(s, `${method}; seed ${seed}: ${row.value}`, X(i), Y(+row.value), color, 13, {square: m !== 0});
    });
    marker(s, names[m], 681, 207 + m * 29, color, 12, {square: m !== 0});
    label(s, names[m].replace('\n', ' '), 693, 193 + m * 29, 330, 27, {size: 17, align: 'left'});
  }
  pairedSeeds.forEach((seed, i) => label(s, String(seed), X(i) - 33, 456, 66, 27, {size: 18}));
  label(s, 'Training seed', 734, 485, 250, 34, {size: 20});
  s.speakerNotes.text = 'Figure 7. All contrasts are multi-horizon soft targets minus the indicated comparator. Native PowerPoint plot objects. Numerical source: Figure 7 plotting CSV for Group B.';
}

{
  const s = chart();
  const services = ['voice_call', 'sensor_data', 'video_streaming', 'file_transfer', 'safety_message'];
  const names = ['Voice', 'Sensor data', 'Video', 'File transfer', 'Safety messaging'];
  title(s, 'a', 'Mean score difference by initial service', 32, 24, 540);
  title(s, 'b', 'Mean score difference by training seed', 577, 24, 520);
  title(s, 'c', 'Score difference by scenario, schedule, and initial service', 32, 359, 1047);
  const initial = axes(s, {x: 196, y: 73, w: 336, h: 204}, [-0.2, 2.8], [0, 5], [0, 0.5, 1, 1.5, 2, 2.5], [], {xgrid: true, xdesc: 'MD-ICDT − TOPSIS (points)'});
  const initialRows = outcome(8, 'a');
  services.forEach((service, i) => {
    const v = +initialRows.find(row => row.service_type === service).value;
    const x = initial.X(v), y = initial.Y(4.5 - i);
    bar(s, `${names[i]} ${v}`, Math.min(x, initial.X(0)), y - 12, Math.abs(x - initial.X(0)), 24, v >= 0 ? green : ochre);
    label(s, names[i], 32, y - 17, 159, 34, {size: 18, align: 'right'});
    label(s, signed(v), x + 4, y - 15, 63, 30, {size: 18, align: 'left'});
  });
  const seed = axes(s, {x: 663, y: 89, w: 405, h: 188}, [-0.55, 4.55], [0, 2.22], [], [0, 0.5, 1, 1.5, 2]);
  label(s, 'MD-ICDT − TOPSIS (points)', 659, 56, 381, 31, {size: 17, align: 'left'});
  const seedRows = outcome(8, 'b');
  pairedSeeds.forEach((v, i) => {
    const value = +seedRows.find(row => +row.seed === v).value;
    bar(s, `Seed ${v}: ${value}`, seed.X(i) - 23, seed.Y(value), 46, seed.Y(0) - seed.Y(value), green);
    label(s, String(v), seed.X(i) - 42, 282, 84, 26, {size: 18});
  });
  label(s, 'Training seed', 743, 310, 244, 32, {size: 20});
  const heatRows = outcome(8, 'c');
  const scenarios = ['heavy_weather_partial_obs', 'open_sea_variable'];
  const rowLabels = ['Heavy weather, partial observations\nFixed schedule', 'Heavy weather, partial observations\nDynamic schedule',
    'Open-sea link disturbances\nFixed schedule', 'Open-sea link disturbances\nDynamic schedule'];
  const schedules = ['fixed', 'dynamic'];
  const max = Math.max(...heatRows.map(row => Math.abs(+row.value)));
  const blend = (a, b, amount) => '#' + a.map((v, i) => Math.round(v + (b[i] - v) * amount).toString(16).padStart(2, '0')).join('');
  const x0 = 357, y0 = 425, w = 142, h = 48;
  names.forEach((name, i) => label(s, i === 4 ? 'Safety message' : name, x0 + w * i - 3, 393, w + 6, 30, {size: 16}));
  rowLabels.forEach((title, ri) => {
    label(s, title, 23, y0 + ri * h, 323, h, {size: 17, align: 'right'});
    services.forEach((service, ci) => {
      const row = heatRows.find(item => item.scenario === scenarios[Math.floor(ri / 2)] &&
        item.business_schedule === schedules[ri % 2] && item.service_type === service);
      const value = +row.value, strength = Math.abs(value) / max;
      const fill = blend([248, 247, 244], value >= 0 ? [51, 117, 95] : [149, 93, 66], strength);
      const x = x0 + w * ci, y = y0 + h * ri;
      bar(s, `${title} / ${names[ci]}: ${row.value}`, x, y, w - 2, h - 2, fill);
      label(s, signed(value), x, y, w - 2, h - 2, {size: 21, color: strength > 0.66 ? '#FFFFFF' : ink});
    });
  });
  s.speakerNotes.text = 'Figure 8. Values show MD-ICDT minus TOPSIS in points. All marks, labels, and matrix cells are editable shapes. Numerical source: Figure 8 plotting CSV for Group A. The open-sea disturbance scenario describes link parameters applied during departure-stage simulation.';
}

const candidate = path.resolve(process.argv[2] ?? path.join(work, 'figures-candidate.pptx'));
await (await PresentationFile.exportPptx(deck)).save(candidate);
console.log(`Exported ${deck.slides.items.length} figures to ${candidate}`);
