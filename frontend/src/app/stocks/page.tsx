"use client"
import React,{useEffect,useState,useMemo,useCallback,useRef} from "react"
import{motion,AnimatePresence}from"framer-motion"
import{ResponsiveContainer,AreaChart,Area,XAxis,YAxis,Tooltip,CartesianGrid,RadarChart,Radar,PolarGrid,PolarAngleAxis,BarChart,Bar,Cell,ReferenceLine,ScatterChart,Scatter,ZAxis}from"recharts"

const API="http://localhost:8000"


interface StockAnalysis{
  ticker:string;company_name?:string;sector?:string
  sentiment_score:number;signal:"BUY"|"SELL"|"HOLD";blended_score?:number;error?:string
  forecast:{predicted_price:number;expected_return:number;last_price:number;lower_bound:number;upper_bound:number;uncertainty:number;lstm_weight?:number;xgb_weight?:number;lstm_return?:number;xgb_return?:number;top_xgb_features?:string[]}
  risk:{volatility:number;var_95:number;var_99:number;cvar_95:number;level:"Low"|"Moderate"|"High"}
  monte_carlo:{expected_price_30d:number;worst_case_5pct:number;best_case_95pct:number}
  sentiment:{average_score:number;confidence:number;article_count:number;signal:string;source_breakdown:Record<string,number>}
}
interface RankedStock{ticker:string;company_name?:string;score:number;signal:string;expected_return:number;sentiment_score:number;risk_level:string;rank:number}
interface MarketData{[key:string]:{price:number|null;change:number|null}}
interface NewsArticle{title:string;description:string;source:string;publishedAt:string;ticker?:string;company_name?:string;themes?:string[];tickers_affected?:string[]}
interface TickerNewsGroup{ticker:string;company_name?:string;signal:string;forecast:Partial<StockAnalysis["forecast"]>;risk:Partial<StockAnalysis["risk"]>;sentiment_score:number;articles:NewsArticle[]}
interface TickerNewsResponse{flat:NewsArticle[];grouped:Record<string,TickerNewsGroup>;total:number;tickers:string[]}
interface Discovery{tickers:string[];themes:string[];scores:Record<string,number>;company_names?:Record<string,string>;source:string;headline_count?:number}

// ─── HELPERS ─────────────────────────────────────────────────────────────────
const pct=(v?:number|null,d=2)=>v==null?"—":`${v>=0?"+":""}${(v*100).toFixed(d)}%`
const usd=(v?:number|null)=>v==null?"—":new Intl.NumberFormat("en-US",{style:"currency",currency:"USD"}).format(v)
const safeArr=<T,>(v:unknown):T[]=>(Array.isArray(v)?(v as T[]):[])
const safeObj=<T extends object>(v:unknown):T=>((v&&typeof v==="object"&&!Array.isArray(v)?v:{})as T)
const clamp=(v:number,a:number,b:number)=>Math.max(a,Math.min(b,v))
function timeAgo(d:string){try{const s=(Date.now()-new Date(d).getTime())/1000;if(s<3600)return`${Math.round(s/60)}m`;if(s<86400)return`${Math.round(s/3600)}h`;return`${Math.round(s/86400)}d`}catch{return""}}
function optimizePortfolio(stocks:StockAnalysis[]){let t=0;const w:Record<string,number>={};stocks.forEach(s=>{const r=s?.forecast?.expected_return??0;if(r>0){w[s.ticker]=r;t+=r}});if(!t)return{};Object.keys(w).forEach(k=>{w[k]=w[k]/t});return w}
function fanData(price:number,mc:StockAnalysis["monte_carlo"]){return Array.from({length:30},(_,i)=>{const t=i/29;return{d:i+1,lo:+(price+(mc.worst_case_5pct-price)*t).toFixed(2),hi:+(price+(mc.best_case_95pct-price)*t).toFixed(2),mid:+(price+(mc.expected_price_30d-price)*t).toFixed(2)}})}

// ─── PERPLEXITY FINANCE THEME ─────────────────────────────────────────────────
// Exact colors from Perplexity Finance: dark bg, white text, green/red for changes
const T={
  bg:"#0f1117",        // main background - very dark gray
  sidebar:"#16181d",   // sidebar slightly lighter
  card:"#1a1d24",      // card background
  cardHover:"#1e2129", // card hover
  border:"#2a2d35",    // borders
  border2:"#222530",   // subtle borders
  tx:"#e8eaf0",        // primary text - off-white
  tx2:"#9499a8",       // secondary text - gray
  tx3:"#5a5f70",       // muted text
  gr:"#23d160",        // green - Perplexity Finance green
  rd:"#ff3a3a",        // red - Perplexity Finance red
  gr_bg:"#0d2b1a",     // green background
  rd_bg:"#2b0d0d",     // red background
  gr_dim:"#166b35",    // dimmer green
  rd_dim:"#8b1919",    // dimmer red
  am:"#f5a623",        // amber/orange for highlights
  bl:"#4c9fff",        // blue accent
  pu:"#9b6dff",        // purple
  fn:"'SF Mono','Fira Code','JetBrains Mono',monospace",
  sf:"-apple-system,'Helvetica Neue',Arial,sans-serif",
}

// Signal badge exactly like Perplexity Finance
const SIG_STYLE:Record<string,{c:string;bg:string;dot:string}> = {
  BUY:{c:T.gr,bg:"rgba(35,209,96,0.12)",dot:T.gr},
  SELL:{c:T.rd,bg:"rgba(255,58,58,0.12)",dot:T.rd},
  HOLD:{c:T.am,bg:"rgba(245,166,35,0.12)",dot:T.am},
}

// Sector colors matching Perplexity Finance palette
const SECTOR_COLOR:Record<string,{light:string;dark:string}> = {
  Technology:{light:"#1a4a7a",dark:"#0d2540"},
  Financials:{light:"#7a4a1a",dark:"#402510"},
  Healthcare:{light:"#1a7a3a",dark:"#0d3018"},
  Energy:{light:"#7a1a1a",dark:"#400d0d"},
  Industrials:{light:"#4a1a7a",dark:"#250d40"},
  "Consumer Cyclical":{light:"#1a7a7a",dark:"#0d3535"},
  "Communication Services":{light:"#7a5a1a",dark:"#402e0d"},
  "Consumer Defensive":{light:"#3a7a1a",dark:"#1d400d"},
  "Basic Materials":{light:"#7a3a1a",dark:"#401d0d"},
  Utilities:{light:"#1a3a7a",dark:"#0d1d40"},
  Unknown:{light:"#3a3a3a",dark:"#1d1d1d"},
}


const STYLES=`
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:${T.bg};--sidebar:${T.sidebar};--card:${T.card};
  --border:${T.border};--border2:${T.border2};
  --tx:${T.tx};--tx2:${T.tx2};--tx3:${T.tx3};
  --gr:${T.gr};--rd:${T.rd};--am:${T.am};--bl:${T.bl};
  --fn:${T.fn};--sf:${T.sf};
}
html,body{background:var(--bg);color:var(--tx);font-family:'Inter',var(--sf);font-size:14px;-webkit-font-smoothing:antialiased}
*{scrollbar-width:thin;scrollbar-color:var(--border) transparent}
::-webkit-scrollbar{width:4px;height:4px}
::-webkit-scrollbar-thumb{background:var(--border);border-radius:4px}
::-webkit-scrollbar-track{background:transparent}
button,input{font-family:'Inter',var(--sf)}
button:focus,input:focus{outline:none}
@keyframes spin{to{transform:rotate(360deg)}}
@keyframes tape{from{transform:translateX(0)}to{transform:translateX(-50%)}}
@keyframes fadeIn{from{opacity:0;transform:translateY(4px)}to{opacity:1;transform:translateY(0)}}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:0.4}}
.row:hover{background:var(--card)!important}
.card:hover{background:var(--cardHover,#1e2129)!important}
.nav-item{display:flex;align-items:center;gap:8px;padding:7px 12px;border-radius:6px;cursor:pointer;transition:background 0.1s;border:none;background:transparent;width:100%;text-align:left;color:var(--tx2);font-size:13px;font-weight:400;font-family:'Inter',var(--sf)}
.nav-item:hover{background:#ffffff08}
.nav-item.active{background:#ffffff10;color:var(--tx);font-weight:500}
.tab-btn{padding:6px 14px;border-radius:6px;border:none;font-size:12px;font-weight:500;cursor:pointer;transition:all 0.15s;font-family:'Inter',var(--sf)}
.tab-btn.active{background:#ffffff18;color:var(--tx)}
.tab-btn.inactive{background:transparent;color:var(--tx3)}
.tab-btn.inactive:hover{background:#ffffff0a;color:var(--tx2)}
`

// ─── TREEMAP ──────────────────────────────────────────────────────────────────
interface TNode{id:string;value:number;label:string;sub?:string;ret:number;signal:string;sector:string}
interface TRect{x:number;y:number;w:number;h:number;node:TNode}

function squarify(nodes:TNode[],x:number,y:number,w:number,h:number):TRect[]{
  if(!nodes.length||w<=2||h<=2)return[]
  const total=nodes.reduce((s,n)=>s+n.value,0)
  if(total<=0)return[]
  const rects:TRect[]=[];let rem=[...nodes],rx=x,ry=y,rw=w,rh=h
  while(rem.length>0){
    const short=Math.min(rw,rh);const isH=rw>=rh
    let row:TNode[]=[],rs=0,best=Infinity
    for(let i=0;i<rem.length;i++){
      const c=[...row,rem[i]];const cs=rs+rem[i].value
      const scale=(rw*rh)/total;const rl=(cs*scale)/short
      const worst=Math.max(...c.map(n=>{const s=(n.value*scale)/rl;return Math.max(rl/s,s/rl)}))
      if(worst>best&&row.length>0)break
      best=worst;row=c;rs=cs
    }
    const sc=(rw*rh)/total;const rl=(rs*sc)/short
    let cx=rx,cy=ry
    row.forEach(n=>{const ns=(n.value*sc)/rl
      if(isH){rects.push({x:cx,y:cy,w:rl,h:ns,node:n});cy+=ns}
      else{rects.push({x:cx,y:cy,w:ns,h:rl,node:n});cx+=ns}
    })
    if(isH){rx+=rl;rw-=rl}else{ry+=rl;rh-=rl}
    rem=rem.slice(row.length)
  }
  return rects
}

// Perplexity Finance exact color scale
function heatColor(ret:number):string{
  if(ret>=0.03)return"#0a5c2a"
  if(ret>=0.02)return"#0d7035"
  if(ret>=0.015)return"#0f8040"
  if(ret>=0.01)return"#129048"
  if(ret>=0.005)return"#15a052"
  if(ret>=0.001)return"#19b560"
  if(ret>0)return"#1ec86a"
  if(ret===0)return"#1a1d24"
  if(ret>-0.001)return"#b51a1a"
  if(ret>-0.005)return"#a01515"
  if(ret>-0.01)return"#8c1010"
  if(ret>-0.015)return"#780c0c"
  if(ret>-0.02)return"#640808"
  if(ret>-0.03)return"#500505"
  return"#3c0303"
}

// ─── ATOMS ────────────────────────────────────────────────────────────────────
const Txt=({s=13,w=400,c,mono=false,children,style={}}:{s?:number;w?:number;c?:string;mono?:boolean;children:React.ReactNode;style?:React.CSSProperties})=>(
  <span style={{fontSize:s,fontWeight:w,color:c||T.tx,fontFamily:mono?T.fn:"'Inter',"+T.sf,...style}}>{children}</span>
)

function Signal({sig,size=11}:{sig:string;size?:number}){
  const st=SIG_STYLE[sig]||SIG_STYLE.HOLD
  return(
    <span style={{display:"inline-flex",alignItems:"center",gap:4,fontSize:size,fontWeight:600,color:st.c,background:st.bg,padding:"2px 7px",borderRadius:4,fontFamily:"'Inter',"+T.sf}}>
      <span style={{width:5,height:5,borderRadius:"50%",background:st.dot,display:"inline-block"}}/>
      {sig}
    </span>
  )
}

function ChangeTag({v}:{v:number}){
  const up=v>=0
  return<span style={{fontSize:12,fontWeight:600,color:up?T.gr:T.rd,fontFamily:"'Inter',"+T.sf}}>{up?"+":""}{(v*100).toFixed(2)}%</span>
}

function Spinner(){
  return<div style={{width:16,height:16,border:`2px solid ${T.border}`,borderTopColor:T.bl,borderRadius:"50%",animation:"spin 0.7s linear infinite"}}/>
}

function Card({children,style={},onClick}:{children:React.ReactNode;style?:React.CSSProperties;onClick?:()=>void}){
  return(
    <div className="card" onClick={onClick}
      style={{background:T.card,border:`1px solid ${T.border}`,borderRadius:8,...style,cursor:onClick?"pointer":"default"}}>{children}</div>
  )
}

function CardHeader({title,right,icon}:{title:string;right?:React.ReactNode;icon?:string}){
  return(
    <div style={{display:"flex",alignItems:"center",justifyContent:"space-between",padding:"12px 16px",borderBottom:`1px solid ${T.border}`}}>
      <div style={{display:"flex",alignItems:"center",gap:8}}>
        {icon&&<span style={{fontSize:14}}>{icon}</span>}
        <Txt s={13} w={600}>{title}</Txt>
      </div>
      {right}
    </div>
  )
}

function SectionSkeleton({lines=4}:{lines?:number}){
  return(
    <div style={{padding:"16px",display:"flex",flexDirection:"column",gap:10}}>
      {Array.from({length:lines}).map((_,i)=>(
        <div key={i} style={{height:14,background:T.border2,borderRadius:4,width:`${100-(i*8)}%`,opacity:0.6}}/>
      ))}
    </div>
  )
}

// ─── TICKER TAPE ──────────────────────────────────────────────────────────────
function Tape({market,btc}:{market:MarketData;btc:string}){
  const items=[...Object.entries(market).map(([k,v])=>({n:k,p:v.price,c:v.change})),{n:"BTC/USD",p:btc?+btc:null,c:null}]
  const all=[...items,...items,...items]
  return(
    <div style={{height:32,background:T.sidebar,borderBottom:`1px solid ${T.border}`,overflow:"hidden",position:"relative",flexShrink:0}}>
      <div style={{position:"absolute",left:0,top:0,bottom:0,width:40,background:`linear-gradient(90deg,${T.sidebar},transparent)`,zIndex:2,pointerEvents:"none"}}/>
      <div style={{position:"absolute",right:0,top:0,bottom:0,width:40,background:`linear-gradient(270deg,${T.sidebar},transparent)`,zIndex:2,pointerEvents:"none"}}/>
      <div style={{display:"flex",width:"max-content",animation:"tape 50s linear infinite",alignItems:"center",height:"100%"}}>
        {all.map((item,i)=>{
          const up=(item.c??0)>=0
          return(
            <div key={i} style={{display:"flex",alignItems:"center",gap:6,padding:"0 18px",borderRight:`1px solid ${T.border2}`,height:"100%",whiteSpace:"nowrap"}}>
              <Txt s={11} c={T.tx2}>{item.n}</Txt>
              <Txt s={11} w={500}>{item.p?usd(item.p):"—"}</Txt>
              {item.c!=null&&<span style={{fontSize:11,color:up?T.gr:T.rd}}>{up?"▲":"▼"}{Math.abs(item.c*100).toFixed(2)}%</span>}
            </div>
          )
        })}
      </div>
    </div>
  )
}

// ─── TREEMAP HEATMAP (Perplexity Finance style) ────────────────────────────────
function Heatmap({sectors,onSelect,selected}:{sectors:Record<string,StockAnalysis[]>;onSelect:(s:StockAnalysis)=>void;selected:StockAnalysis|null}){
  const ref=useRef<HTMLDivElement>(null)
  const [dims,setDims]=useState({w:900,h:480})
  const [tooltip,setTooltip]=useState<{x:number;y:number;node:TNode}|null>(null)

  useEffect(()=>{
    const el=ref.current;if(!el)return
    const ro=new ResizeObserver(([e])=>{if(e)setDims({w:e.contentRect.width,h:e.contentRect.height})})
    ro.observe(el);setDims({w:el.clientWidth||900,h:el.clientHeight||480})
    return()=>ro.disconnect()
  },[])

  const PAD=1,HDR=22
  const sectorData=useMemo(()=>
    Object.entries(sectors).filter(([s])=>s!=="Unknown").concat(Object.entries(sectors).filter(([s])=>s==="Unknown"))
    .map(([sector,stocks])=>({
      sector,
      val:stocks.reduce((a,s)=>a+Math.max(Math.abs(s.forecast?.expected_return??0)*200+3,3),0),
      items:stocks.map(s=>({
        id:s.ticker,
        value:Math.max(Math.abs(s.forecast?.expected_return??0)*200+3,3),
        label:s.ticker,sub:s.company_name&&s.company_name!==s.ticker?s.company_name:undefined,
        ret:s.forecast?.expected_return??0,signal:s.signal,sector
      }as TNode))
    }))
  ,[sectors])

  const W=dims.w,H=dims.h
  const sectNodes:TNode[]=sectorData.map(d=>({id:d.sector,value:d.val,label:d.sector,ret:0,signal:"HOLD",sector:d.sector}))
  const sectRects=squarify(sectNodes,0,0,W,H)
  const allStock:TRect[]=[]
  sectRects.forEach(sr=>{
    const sd=sectorData.find(d=>d.sector===sr.node.id);if(!sd)return
    const ix=sr.x+PAD,iy=sr.y+HDR,iw=sr.w-PAD*2,ih=sr.h-HDR-PAD
    if(iw>4&&ih>4)allStock.push(...squarify(sd.items,ix,iy,iw,ih))
  })

  return(
    <div style={{display:"flex",flexDirection:"column",gap:0}}>
      <div ref={ref} style={{width:"100%",height:480,position:"relative",borderRadius:8,overflow:"hidden",background:"#0a0c10",border:`1px solid ${T.border}`}}>
        <svg width={W} height={H} style={{display:"block",position:"absolute",inset:0}}>
          {/* Sector blocks */}
          {sectRects.map(sr=>{
            const sc=SECTOR_COLOR[sr.node.id]||SECTOR_COLOR.Unknown
            return(
              <g key={`sect-${sr.node.id}`}>
                <rect x={sr.x} y={sr.y} width={sr.w} height={sr.h} fill={sc.dark} stroke={T.bg} strokeWidth={2}/>
                <text x={sr.x+7} y={sr.y+15} fontFamily="'Inter',sans-serif" fontSize={Math.min(Math.max(sr.w/16,9),12)} fontWeight={600}
                  fill={`${sc.light.replace("#","#")}` } opacity={0.9} style={{userSelect:"none" as any,pointerEvents:"none" as any}}>
                  {sr.w>80?sr.node.id:""}
                </text>
              </g>
            )
          })}
          {/* Stock blocks */}
          {allStock.map(r=>{
            const bg=heatColor(r.node.ret)
            const isSel=selected?.ticker===r.node.id
            const sw=r.w,sh=r.h
            const showTicker=sw>22&&sh>16
            const showPct=sw>36&&sh>30
            const showName=sw>80&&sh>50
            const fs=clamp(sw/6,7,14)
            return(
              <g key={`stk-${r.node.id}`} style={{cursor:"pointer"}}
                onClick={()=>{const s=Object.values(sectors).flat().find(x=>x.ticker===r.node.id);if(s)onSelect(s)}}
                onMouseEnter={e=>{const br=ref.current?.getBoundingClientRect();const gr=(e.currentTarget as SVGGElement).getBoundingClientRect();if(br)setTooltip({x:gr.left-br.left+sw/2,y:gr.top-br.top,node:r.node})}}
                onMouseLeave={()=>setTooltip(null)}>
                <rect x={r.x+0.5} y={r.y+0.5} width={Math.max(sw-1,0)} height={Math.max(sh-1,0)} rx={2}
                  fill={bg} stroke={isSel?"rgba(255,255,255,0.8)":T.bg} strokeWidth={isSel?1.5:0.8} opacity={0.95}/>
                {showTicker&&(
                  <text x={r.x+sw/2} y={r.y+sh/2+(showPct?-7:0)} textAnchor="middle" dominantBaseline="middle"
                    fontFamily="'Inter',sans-serif" fontSize={clamp(fs,7,13)} fontWeight={700}
                    fill="rgba(255,255,255,0.95)" style={{userSelect:"none" as any,pointerEvents:"none" as any}}>
                    {r.node.label}
                  </text>
                )}
                {showPct&&(
                  <text x={r.x+sw/2} y={r.y+sh/2+(showTicker?9:0)} textAnchor="middle" dominantBaseline="middle"
                    fontFamily="'SF Mono','Fira Code',monospace" fontSize={clamp(fs-2,6,11)}
                    fill="rgba(255,255,255,0.75)" style={{userSelect:"none" as any,pointerEvents:"none" as any}}>
                    {pct(r.node.ret,2)}
                  </text>
                )}
                {showName&&r.node.sub&&(
                  <text x={r.x+sw/2} y={r.y+sh/2+(showTicker?19:showPct?10:0)} textAnchor="middle" dominantBaseline="middle"
                    fontFamily="'Inter',sans-serif" fontSize={clamp(fs-4,5,9)}
                    fill="rgba(255,255,255,0.45)" style={{userSelect:"none" as any,pointerEvents:"none" as any}}>
                    {r.node.sub.length>22?r.node.sub.slice(0,22)+"…":r.node.sub}
                  </text>
                )}
              </g>
            )
          })}
        </svg>
        {/* Tooltip — exact Perplexity Finance style */}
        {tooltip&&(
          <div style={{position:"absolute",left:Math.min(tooltip.x+12,W-200),top:Math.max(tooltip.y-100,4),
            pointerEvents:"none",zIndex:50,background:"#1e2229",border:`1px solid ${T.border}`,borderRadius:8,
            padding:"10px 14px",minWidth:180,boxShadow:"0 8px 24px rgba(0,0,0,0.5)"}}>
            <div style={{fontSize:15,fontWeight:700,color:T.tx,marginBottom:2,fontFamily:"'Inter',sans-serif"}}>{tooltip.node.label}</div>
            {tooltip.node.sub&&<div style={{fontSize:11,color:T.tx2,marginBottom:8,fontFamily:"'Inter',sans-serif"}}>{tooltip.node.sub}</div>}
            <div style={{display:"flex",alignItems:"center",gap:8,marginBottom:6}}>
              <span style={{fontSize:16,fontWeight:700,color:tooltip.node.ret>=0?T.gr:T.rd,fontFamily:"'Inter',sans-serif"}}>{pct(tooltip.node.ret)}</span>
              <Signal sig={tooltip.node.signal} size={10}/>
            </div>
            <div style={{fontSize:10,color:T.tx3,fontFamily:"'Inter',sans-serif"}}>{tooltip.node.sector}</div>
          </div>
        )}
      </div>
      {/* Legend */}
      <div style={{display:"flex",alignItems:"center",gap:10,padding:"8px 2px"}}>
        <span style={{fontSize:11,color:T.rd,fontFamily:"'SF Mono',monospace"}}>−3%</span>
        <div style={{flex:1,height:4,borderRadius:2,background:"linear-gradient(90deg,#3c0303,#a01515,#1a1d24,#19b560,#0a5c2a)"}}/>
        <span style={{fontSize:11,color:T.gr,fontFamily:"'SF Mono',monospace"}}>+3%</span>
        <span style={{fontSize:10,color:T.tx3,marginLeft:8}}>Sized by signal strength · Colored by expected return</span>
      </div>
    </div>
  )
}

// ─── NEWS CARD ────────────────────────────────────────────────────────────────
function NewsCard({article,i}:{article:NewsArticle;i:number}){
  return(
    <motion.div initial={{opacity:0,y:4}} animate={{opacity:1,y:0}} transition={{delay:i*0.03}}
      className="row" style={{padding:"12px 16px",borderBottom:`1px solid ${T.border2}`,display:"flex",gap:12,cursor:"pointer"}}>
      <div style={{flexShrink:0,paddingTop:1}}>
        <Txt s={10} c={T.tx3}>{timeAgo(article.publishedAt)}</Txt>
      </div>
      <div style={{flex:1,minWidth:0}}>
        <div style={{display:"flex",justifyContent:"space-between",gap:12,marginBottom:4}}>
          <Txt s={13} w={500} c={T.tx} style={{lineHeight:1.45,display:"block"}}>{article.title}</Txt>
          <span style={{fontSize:10,color:T.tx3,background:T.card,border:`1px solid ${T.border}`,padding:"2px 6px",borderRadius:4,flexShrink:0,marginTop:1,fontFamily:"'Inter',sans-serif"}}>{(article.source||"").toUpperCase().slice(0,12)}</span>
        </div>
        {article.description&&<Txt s={11} c={T.tx2} style={{lineHeight:1.5,display:"-webkit-box",WebkitLineClamp:2,WebkitBoxOrient:"vertical" as any,overflow:"hidden",marginBottom:6}}>{article.description}</Txt>}
        <div style={{display:"flex",gap:4,flexWrap:"wrap"}}>
          {(article.themes||[]).slice(0,3).map(t=>(
            <span key={t} style={{fontSize:10,color:T.am,background:"rgba(245,166,35,0.1)",border:"1px solid rgba(245,166,35,0.2)",padding:"1px 6px",borderRadius:3,fontFamily:"'Inter',sans-serif"}}>{t}</span>
          ))}
          {(article.tickers_affected||[]).slice(0,4).map(t=>(
            <span key={t} style={{fontSize:10,color:T.bl,background:"rgba(76,159,255,0.1)",border:"1px solid rgba(76,159,255,0.2)",padding:"1px 6px",borderRadius:3,fontFamily:"'Inter',sans-serif"}}>{t}</span>
          ))}
        </div>
      </div>
    </motion.div>
  )
}

function NewsGroup({ticker,group}:{ticker:string;group:TickerNewsGroup}){
  const [open,setOpen]=useState(false)
  const arts=group.articles||[];const show=open?arts:arts.slice(0,3)
  const st=SIG_STYLE[group.signal||"HOLD"]||SIG_STYLE.HOLD
  return(
    <Card style={{overflow:"hidden"}}>
      <div onClick={()=>setOpen(e=>!e)} style={{display:"flex",alignItems:"center",gap:12,padding:"12px 16px",cursor:"pointer",background:T.card,borderBottom:`1px solid ${T.border}`}}>
        <div style={{width:3,alignSelf:"stretch",background:st.c,borderRadius:2,flexShrink:0}}/>
        <div style={{flex:1}}>
          <div style={{display:"flex",alignItems:"center",gap:8,marginBottom:2}}>
            <Txt s={14} w={700}>{ticker}</Txt>
            {group.company_name&&group.company_name!==ticker&&<Txt s={11} c={T.tx2}>{group.company_name}</Txt>}
            <Signal sig={group.signal||"HOLD"} size={10}/>
          </div>
          {group.forecast?.expected_return!=null&&(
            <div style={{display:"flex",gap:16}}>
              <span style={{fontSize:11,color:T.tx2,fontFamily:"'Inter',sans-serif"}}>Return: <span style={{color:(group.forecast.expected_return||0)>=0?T.gr:T.rd,fontWeight:600}}>{pct(group.forecast.expected_return)}</span></span>
              {group.forecast.predicted_price&&<span style={{fontSize:11,color:T.tx2}}>Target: <span style={{color:T.tx,fontWeight:600}}>{usd(group.forecast.predicted_price)}</span></span>}
            </div>
          )}
        </div>
        <div style={{display:"flex",alignItems:"center",gap:8,flexShrink:0}}>
          <Txt s={11} c={T.tx3}>{arts.length} articles</Txt>
          <span style={{color:T.tx3,fontSize:11,transform:open?"rotate(180deg)":"none",display:"inline-block",transition:"0.2s"}}>▾</span>
        </div>
      </div>
      <div>
        {show.map((a,i)=><NewsCard key={`${ticker}-${i}`} article={a} i={i}/>)}
        {arts.length>3&&(
          <div onClick={()=>setOpen(e=>!e)} style={{padding:"8px 16px",textAlign:"center",cursor:"pointer",borderTop:`1px solid ${T.border2}`}}>
            <Txt s={11} c={T.bl}>{open?`Show less ▲`:`Show ${arts.length-3} more ▼`}</Txt>
          </div>
        )}
      </div>
    </Card>
  )
}

// ─── CHART TOOLTIP ────────────────────────────────────────────────────────────
function ChartTip({active,payload,label}:any){
  if(!active||!payload?.length)return null
  return(
    <div style={{background:T.card,border:`1px solid ${T.border}`,borderRadius:6,padding:"8px 12px",fontSize:11,fontFamily:"'Inter',sans-serif"}}>
      <div style={{color:T.tx2,marginBottom:4}}>Day {label}</div>
      {payload.map((p:any,i:number)=>(
        <div key={i} style={{display:"flex",alignItems:"center",gap:8,marginBottom:2}}>
          <div style={{width:8,height:2,background:p.stroke||p.color,borderRadius:1}}/>
          <span style={{color:T.tx2}}>{p.name}</span>
          <span style={{color:T.tx,fontWeight:600,marginLeft:"auto"}}>{usd(p.value)}</span>
        </div>
      ))}
    </div>
  )
}

// ─── NAV TABS ─────────────────────────────────────────────────────────────────
type Tab="Overview"|"Heatmap"|"Signals"|"Monte Carlo"|"News"|"Themes"|"Portfolio"
const TABS:{id:Tab;label:string}[]=[
  {id:"Overview",label:"Overview"},
  {id:"Heatmap",label:"Heatmap"},
  {id:"Signals",label:"Signals"},
  {id:"Monte Carlo",label:"Monte Carlo"},
  {id:"News",label:"News"},
  {id:"Themes",label:"Themes"},
  {id:"Portfolio",label:"Portfolio"},
]

// ─── MAIN PAGE ────────────────────────────────────────────────────────────────
export default function StocksPage(){
  const [mounted,setMounted]=useState(false)
  const [tab,setTab]=useState<Tab>("Overview")
  const [analyses,setAnalyses]=useState<StockAnalysis[]>([])
  const [ranked,setRanked]=useState<RankedStock[]>([])
  const [market,setMarket]=useState<MarketData>({})
  const [tickerNews,setTickerNews]=useState<TickerNewsResponse|null>(null)
  const [newsLoading,setNewsLoading]=useState(false)
  const [sectors,setSectors]=useState<Record<string,StockAnalysis[]>>({})
  const [discovery,setDiscovery]=useState<Discovery|null>(null)
  const [btc,setBtc]=useState("")
  const [clock,setClock]=useState("")
  const [analysisLoading,setAnalysisLoading]=useState(false)
  const [error,setError]=useState<string|null>(null)
  const [selected,setSelected]=useState<StockAnalysis|null>(null)
  const [newsSearch,setNewsSearch]=useState("")
  const [newsFilter,setNewsFilter]=useState("all")
  const [sidebarOpen,setSidebarOpen]=useState(true)

  useEffect(()=>{setMounted(true)},[])
  useEffect(()=>{const id=setInterval(()=>setClock(new Date().toLocaleTimeString("en-US",{hour12:false})),1000);return()=>clearInterval(id)},[])
  useEffect(()=>{
    try{const ws=new WebSocket("wss://stream.binance.com:9443/ws/btcusdt@trade");ws.onmessage=e=>{const d=JSON.parse(e.data);setBtc((+d.p).toFixed(2))};return()=>ws.close()}catch{}
  },[])

  const fetchNews=useCallback(async(tickers:string[])=>{
    if(!tickers.length)return;setNewsLoading(true)
    try{const res=await fetch(`${API}/news/for-tickers`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({tickers,limit:8,max_workers:6})}).then(r=>r.json());setTickerNews(res)}
    catch{}finally{setNewsLoading(false)}
  },[])

  const load=useCallback(async()=>{
    setError(null)
    const [disc,mkt]=await Promise.all([
      fetch(`${API}/discover`).then(r=>r.json()).catch(()=>({tickers:["AAPL","MSFT","NVDA","GOOGL","AMZN","META","TSLA","JPM","LMT","XOM"],themes:[],scores:{},source:"fallback"})),
      fetch(`${API}/market`).then(r=>r.json()).catch(()=>({})),
    ])
    setDiscovery(disc);setMarket(safeObj<MarketData>(mkt?.data??mkt))
    setAnalysisLoading(true)
    try{
      const b=await fetch(`${API}/discover/analyze`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({max_tickers:20,max_workers:6})}).then(r=>r.json()).catch(()=>({}))
      const ra:StockAnalysis[]=safeArr(b?.analyses);const rr:RankedStock[]=safeArr(b?.ranked)
      const ns:Record<string,StockAnalysis[]>={}
      ra.forEach(s=>{const sec=(s as any).sector||"Unknown";if(!ns[sec])ns[sec]=[];ns[sec].push(s)})
      if(b?.discovery)setDiscovery(b.discovery)
      setAnalyses(ra);setRanked(rr);setSectors(ns)
      const f=ra.find(s=>!s.error&&s.forecast);if(f)setSelected(f)
      const tk=ra.filter(s=>!s.error).map(s=>s.ticker);if(tk.length)fetchNews(tk)
    }catch(e:any){setError(e?.message||"Analysis failed")}
    finally{setAnalysisLoading(false)}
  },[fetchNews])

  useEffect(()=>{load()},[load])

  const valid=useMemo(()=>analyses.filter(s=>!s.error&&s.forecast),[analyses])
  const top=useMemo(()=>[...valid].sort((a,b)=>b.forecast.expected_return-a.forecast.expected_return).slice(0,8),[valid])
  const pf=useMemo(()=>optimizePortfolio(valid),[valid])
  const mcData=useMemo(()=>selected?.forecast&&selected?.monte_carlo?fanData(selected.forecast.last_price,selected.monte_carlo):[],[selected])
  const radar=useMemo(()=>!selected?[]:[
    {m:"Sentiment",v:clamp((selected.sentiment_score+1)*50,0,100)},
    {m:"Return",v:clamp((selected.forecast?.expected_return??0)*800,0,100)},
    {m:"Safety",v:selected.risk?.level==="Low"?85:selected.risk?.level==="Moderate"?50:18},
    {m:"Momentum",v:clamp((selected.forecast?.expected_return??0)*400+50,0,100)},
    {m:"Conviction",v:Math.round((selected.forecast?.lstm_weight??0.6)*100)},
  ],[selected])

  const buys=valid.filter(s=>s.signal==="BUY").length
  const sells=valid.filter(s=>s.signal==="SELL").length
  const holds=valid.filter(s=>s.signal==="HOLD").length
  const newsGrouped=safeObj<Record<string,TickerNewsGroup>>(tickerNews?.grouped)
  const newsTotal=tickerNews?.total??0
  const discTickers=safeArr<string>(discovery?.tickers)

  const filteredGroups=useMemo(()=>
    Object.entries(newsGrouped).filter(([ticker,group])=>{
      if(newsFilter!=="all"&&ticker!==newsFilter)return false
      if(newsSearch){const q=newsSearch.toLowerCase();return group.articles.some(a=>(a.title||"").toLowerCase().includes(q)||(a.description||"").toLowerCase().includes(q))}
      return true
    }),[newsGrouped,newsFilter,newsSearch])

  if(!mounted)return null

  // Avg sentiment for Fear/Greed
  const avgSent=valid.length>0?valid.reduce((a,s)=>a+s.sentiment_score,0)/valid.length:0
  const fgScore=Math.round(clamp((avgSent+1)*50+((buys-sells)/Math.max(valid.length,1))*25,0,100))
  const fgLabel=fgScore>=70?"Extreme Greed":fgScore>=55?"Greed":fgScore>=45?"Neutral":fgScore>=30?"Fear":"Extreme Fear"
  const fgColor=fgScore>=60?T.gr:fgScore>=45?T.am:T.rd

  return(
    <>
      <style>{STYLES}</style>
      <div style={{display:"flex",flexDirection:"column",height:"100vh",background:T.bg,overflow:"hidden"}}>

        {/* ══ TOP HEADER — Perplexity Finance exact layout ══ */}
        <header style={{height:48,background:T.sidebar,borderBottom:`1px solid ${T.border}`,display:"flex",alignItems:"center",padding:"0 16px",gap:16,flexShrink:0,zIndex:20}}>
          {/* Logo */}
          <div style={{display:"flex",alignItems:"center",gap:8,flexShrink:0}}>
            <div style={{width:26,height:26,background:"linear-gradient(135deg,#4c9fff,#9b6dff)",borderRadius:6,display:"flex",alignItems:"center",justifyContent:"center"}}>
              <svg width="14" height="14" viewBox="0 0 14 14" fill="none">
                <path d="M2 11L7 2L12 11" stroke="white" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"/>
                <path d="M4 8H10" stroke="white" strokeWidth="1.4" strokeLinecap="round"/>
              </svg>
            </div>
            <Txt s={14} w={700}>StockSphere</Txt>
          </div>

          <div style={{width:1,height:20,background:T.border}}/>

          {/* Status */}
          <div style={{display:"flex",alignItems:"center",gap:6}}>
            <span style={{width:7,height:7,borderRadius:"50%",background:analysisLoading?"#f5a623":T.gr,animation:analysisLoading?"pulse 1.2s ease-in-out infinite":"none",display:"inline-block"}}/>
            <Txt s={11} c={T.tx2}>{analysisLoading?"Analysing...":newsLoading?"Fetching news...":"Live"}</Txt>
          </div>

          {discovery?.source==="news_discovery"&&(
            <span style={{fontSize:11,color:T.tx2,background:T.card,border:`1px solid ${T.border}`,padding:"2px 8px",borderRadius:4,fontFamily:"'Inter',sans-serif"}}>
              {discTickers.length} stocks · {discovery?.headline_count||0} headlines
            </span>
          )}

          {/* Tab bar — Perplexity Finance style top tabs */}
          <div style={{display:"flex",gap:2,marginLeft:8}}>
            {TABS.map(t=>(
              <button key={t.id} onClick={()=>setTab(t.id)}
                className={`tab-btn ${tab===t.id?"active":"inactive"}`}>
                {t.label}
              </button>
            ))}
          </div>

          {/* Right side */}
          <div style={{marginLeft:"auto",display:"flex",alignItems:"center",gap:12}}>
            <div style={{display:"flex",alignItems:"center",gap:6,background:T.card,border:`1px solid ${T.border}`,padding:"4px 10px",borderRadius:6}}>
              <span style={{fontSize:12,color:"#f5a623"}}>₿</span>
              <Txt s={12} w={600} c="#f5a623">${btc||"···"}</Txt>
            </div>
            <Txt s={11} c={T.tx3}>{clock}</Txt>
            <button onClick={load} disabled={analysisLoading}
              style={{fontSize:12,fontWeight:500,color:analysisLoading?T.tx3:T.tx,background:T.card,border:`1px solid ${T.border}`,padding:"5px 14px",borderRadius:6,cursor:analysisLoading?"not-allowed":"pointer",fontFamily:"'Inter',sans-serif",transition:"all 0.15s"}}>
              {analysisLoading?"Running…":"Refresh"}
            </button>
          </div>
        </header>

        <Tape market={market} btc={btc}/>

        {/* Error */}
        <AnimatePresence>
          {error&&(
            <motion.div initial={{height:0,opacity:0}} animate={{height:"auto",opacity:1}} exit={{height:0,opacity:0}}
              style={{background:"rgba(255,58,58,0.08)",borderBottom:`1px solid rgba(255,58,58,0.2)`,padding:"8px 16px",display:"flex",gap:10,alignItems:"center",flexShrink:0}}>
              <Txt s={11} c={T.rd} w={600}>Error</Txt>
              <Txt s={11} c={T.tx2}>{error}</Txt>
              <span onClick={load} style={{color:T.rd,fontSize:11,textDecoration:"underline",cursor:"pointer",marginLeft:"auto",fontFamily:"'Inter',sans-serif"}}>Retry</span>
            </motion.div>
          )}
        </AnimatePresence>

        {/* ══ BODY ══ */}
        <div style={{display:"flex",flex:1,overflow:"hidden"}}>

          {/* LEFT SIDEBAR — Perplexity Finance style */}
          <aside style={{width:sidebarOpen?220:0,flexShrink:0,background:T.sidebar,borderRight:`1px solid ${T.border}`,overflow:"hidden",transition:"width 0.2s",display:"flex",flexDirection:"column"}}>
            <div style={{padding:"12px 8px",display:"flex",flexDirection:"column",gap:2}}>
              <Txt s={10} c={T.tx3} style={{padding:"4px 8px",letterSpacing:"0.08em",display:"block"}}>NAVIGATION</Txt>
              {TABS.map(t=>(
                <button key={t.id} onClick={()=>setTab(t.id)} className={`nav-item${tab===t.id?" active":""}`}>
                  {t.label}
                  {t.id==="News"&&newsTotal>0&&(
                    <span style={{marginLeft:"auto",fontSize:10,color:T.am,background:"rgba(245,166,35,0.15)",padding:"1px 5px",borderRadius:3,fontFamily:"'Inter',sans-serif"}}>{newsTotal}</span>
                  )}
                </button>
              ))}
            </div>

            {/* Sentiment / Fear Greed */}
            {!analysisLoading&&valid.length>0&&(
              <div style={{margin:"8px 8px 0",background:T.card,border:`1px solid ${T.border}`,borderRadius:8,padding:"12px"}}>
                <Txt s={10} c={T.tx3} style={{letterSpacing:"0.08em",display:"block",marginBottom:8}}>SENTIMENT INDEX</Txt>
                <div style={{display:"flex",alignItems:"baseline",gap:6,marginBottom:6}}>
                  <Txt s={22} w={700} c={fgColor}>{fgScore}</Txt>
                  <Txt s={11} c={fgColor} w={600}>{fgLabel}</Txt>
                </div>
                <div style={{height:4,background:T.border2,borderRadius:2,overflow:"hidden",marginBottom:8}}>
                  <motion.div initial={{width:0}} animate={{width:`${fgScore}%`}} transition={{duration:0.8,ease:"easeOut"}}
                    style={{height:"100%",background:`linear-gradient(90deg,${T.rd},${T.am},${T.gr})`,borderRadius:2}}/>
                </div>
                <div style={{display:"flex",justifyContent:"space-between"}}>
                  <Txt s={9} c={T.tx3}>Fear</Txt>
                  <Txt s={9} c={T.tx3}>Greed</Txt>
                </div>
              </div>
            )}

            {/* Stats */}
            <div style={{marginTop:"auto",padding:"12px 16px",borderTop:`1px solid ${T.border}`}}>
              {[
                ["Analyzed",analysisLoading?"…":String(valid.length),T.tx],
                ["Discovered",String(discTickers.length),T.tx],
                ["News",String(newsTotal),T.am],
                ["B / H / S",`${buys} / ${holds} / ${sells}`,T.gr],
              ].map(([l,v,c])=>(
                <div key={l as string} style={{display:"flex",justifyContent:"space-between",alignItems:"center",marginBottom:7}}>
                  <Txt s={11} c={T.tx3}>{l as string}</Txt>
                  <Txt s={11} w={600} c={c as string}>{v as string}</Txt>
                </div>
              ))}
              <div style={{marginTop:10,padding:"8px",background:`rgba(76,159,255,0.06)`,border:`1px solid rgba(76,159,255,0.15)`,borderRadius:6}}>
                <Txt s={9} c={T.bl} style={{letterSpacing:"0.08em",display:"block",marginBottom:2}}>ENGINE</Txt>
                <Txt s={11} w={700} c={T.bl}>FinBERT + LSTM</Txt>
                <Txt s={9} c={T.tx3} style={{display:"block",marginTop:1}}>+ XGBoost + Monte Carlo</Txt>
              </div>
            </div>
          </aside>

          {/* ══ MAIN CONTENT ══ */}
          <main style={{flex:1,overflow:"auto",background:T.bg}}>
            <AnimatePresence mode="wait">
              <motion.div key={tab} initial={{opacity:0,y:6}} animate={{opacity:1,y:0}} exit={{opacity:0}} transition={{duration:0.15}}
                style={{padding:16,display:"flex",flexDirection:"column",gap:12}}>

                {/* ════ OVERVIEW ════ */}
                {tab==="Overview"&&(
                  <>
                    {/* KPI row */}
                    <div style={{display:"grid",gridTemplateColumns:"repeat(5,1fr)",gap:10}}>
                      {[
                        {l:"Stocks Analyzed",v:analysisLoading?"—":String(valid.length),c:T.tx,b:T.bl},
                        {l:"Buy Signals",v:analysisLoading?"—":String(buys),c:T.gr,b:T.gr},
                        {l:"Hold Signals",v:analysisLoading?"—":String(holds),c:T.am,b:T.am},
                        {l:"Sell Signals",v:analysisLoading?"—":String(sells),c:T.rd,b:T.rd},
                        {l:"News Articles",v:String(newsTotal),c:T.bl,b:T.bl},
                      ].map((k,i)=>(
                        <motion.div key={k.l} initial={{opacity:0,y:8}} animate={{opacity:1,y:0}} transition={{delay:i*0.05}}>
                          <Card style={{padding:"14px 16px",borderTop:`2px solid ${k.b}`}}>
                            <Txt s={10} c={T.tx3} style={{letterSpacing:"0.06em",display:"block",marginBottom:6}}>{k.l.toUpperCase()}</Txt>
                            <Txt s={26} w={700} c={k.c}>{k.v}</Txt>
                          </Card>
                        </motion.div>
                      ))}
                    </div>

                    {/* Live themes */}
                    {(discovery?.themes||[]).length>0&&(
                      <Card style={{padding:"10px 14px"}}>
                        <div style={{display:"flex",alignItems:"center",gap:8,flexWrap:"wrap"}}>
                          <Txt s={10} c={T.tx3}>THEMES</Txt>
                          <div style={{width:1,height:12,background:T.border}}/>
                          {(discovery?.themes||[]).slice(0,14).map(t=>(
                            <span key={t} style={{fontSize:11,color:T.am,background:"rgba(245,166,35,0.1)",border:"1px solid rgba(245,166,35,0.2)",padding:"2px 8px",borderRadius:4,fontFamily:"'Inter',sans-serif"}}>{t}</span>
                          ))}
                        </div>
                      </Card>
                    )}

                    {/* 3-column grid */}
                    <div style={{display:"grid",gridTemplateColumns:"300px 1fr 210px",gap:12,alignItems:"start"}}>

                      {/* Top Picks */}
                      <Card>
                        <CardHeader title="AI Top Picks" icon="⭐" right={<Txt s={11} c={T.tx3}>{analysisLoading?"loading…":top.length+" stocks"}</Txt>}/>
                        {analysisLoading?<SectionSkeleton/>:top.length===0
                          ?<div style={{padding:32,textAlign:"center"}}><Txt s={12} c={T.tx3}>No predictions yet</Txt></div>
                          :top.map((s,i)=>(
                            <div key={s.ticker} className="row" onClick={()=>setSelected(s)}
                              style={{display:"flex",alignItems:"center",gap:10,padding:"10px 14px",cursor:"pointer",
                                borderBottom:i<top.length-1?`1px solid ${T.border2}`:"none",
                                borderLeft:selected?.ticker===s.ticker?`2px solid ${T.am}`:"2px solid transparent",
                                background:selected?.ticker===s.ticker?"rgba(245,166,35,0.04)":undefined}}>
                              <Txt s={11} c={T.tx3} w={600}>{String(i+1).padStart(2,"0")}</Txt>
                              <div style={{flex:1,minWidth:0}}>
                                <div style={{display:"flex",alignItems:"center",gap:6,marginBottom:2}}>
                                  <Txt s={13} w={700}>{s.ticker}</Txt>
                                  {s.company_name&&s.company_name!==s.ticker&&<Txt s={10} c={T.tx3}>{s.company_name.slice(0,18)}</Txt>}
                                </div>
                                <div style={{display:"flex",alignItems:"center",gap:6}}>
                                  <Signal sig={s.signal} size={9}/>
                                  <Txt s={10} c={T.tx3}>Sent {(s.sentiment_score||0).toFixed(3)}</Txt>
                                </div>
                              </div>
                              <div style={{textAlign:"right",flexShrink:0}}>
                                <ChangeTag v={s.forecast.expected_return}/>
                                <div style={{fontSize:10,color:T.tx3,marginTop:1}}>{usd(s.forecast.predicted_price)}</div>
                              </div>
                            </div>
                          ))
                        }
                      </Card>

                      {/* Detail Panel */}
                      <Card>
                        <CardHeader
                          title={selected?`${selected.ticker}${selected.company_name&&selected.company_name!==selected.ticker?" — "+selected.company_name:""}`:analysisLoading?"Analysing...":"Select a Stock"}
                          right={selected&&<Signal sig={selected.signal}/>}/>
                        {analysisLoading&&!selected
                          ?<SectionSkeleton lines={6}/>
                          :selected&&!selected.error?(
                            <div style={{padding:16,display:"flex",flexDirection:"column",gap:14}}>
                              <div style={{display:"grid",gridTemplateColumns:"repeat(4,1fr)",gap:8}}>
                                {[
                                  {l:"Pred. Price",v:usd(selected.forecast.predicted_price),c:T.tx},
                                  {l:"Exp. Return",v:pct(selected.forecast.expected_return),c:selected.forecast.expected_return>=0?T.gr:T.rd},
                                  {l:"Volatility",v:pct(selected.risk?.volatility),c:T.am},
                                  {l:"VaR 95%",v:pct(selected.risk?.var_95),c:T.rd},
                                ].map(m=>(
                                  <div key={m.l} style={{background:T.bg,border:`1px solid ${T.border}`,borderRadius:6,padding:"10px 12px"}}>
                                    <Txt s={10} c={T.tx3} style={{letterSpacing:"0.06em",display:"block",marginBottom:5}}>{m.l.toUpperCase()}</Txt>
                                    <Txt s={16} w={700} c={m.c}>{m.v}</Txt>
                                  </div>
                                ))}
                              </div>
                              <div style={{height:200}}>
                                <ResponsiveContainer width="100%" height="100%">
                                  <RadarChart data={radar} margin={{top:8,right:28,bottom:8,left:28}}>
                                    <PolarGrid stroke={T.border}/>
                                    <PolarAngleAxis dataKey="m" tick={{fill:T.tx3,fontSize:9,fontFamily:"'Inter',sans-serif"}}/>
                                    <Radar dataKey="v" stroke={T.am} fill={T.am} fillOpacity={0.1} strokeWidth={1.5} dot={{fill:T.am,r:2}}/>
                                  </RadarChart>
                                </ResponsiveContainer>
                              </div>
              -                {/* Sentiment bar */}
                              <div>
                                <div style={{display:"flex",justifyContent:"space-between",marginBottom:5}}>
                                  <Txt s={10} c={T.tx3}>Sentiment Score</Txt>
                                  <Txt s={11} w={600} c={(selected.sentiment_score||0)>=0?T.gr:T.rd}>{(selected.sentiment_score||0)>=0?"+":""}{(selected.sentiment_score||0).toFixed(4)}</Txt>
                                </div>
                                <div style={{height:4,background:T.border2,borderRadius:2,overflow:"hidden"}}>
                                  <motion.div initial={{width:0}} animate={{width:`${clamp((selected.sentiment_score+1)*50,0,100)}%`}} transition={{duration:0.8}}
                                    style={{height:"100%",background:`linear-gradient(90deg,${T.rd},${T.am},${T.gr})`,borderRadius:2}}/>
                                </div>
                                <div style={{display:"flex",justifyContent:"space-between",marginTop:3}}>
                                  <Txt s={9} c={T.tx3}>−1.0 Bearish</Txt>
                                  <Txt s={9} c={T.tx3}>+1.0 Bullish</Txt>
                                </div>
                              </div>
                              {/* Source breakdown */}
                              {selected.sentiment?.source_breakdown&&Object.keys(selected.sentiment.source_breakdown).length>0&&(
                                <div>
                                  <Txt s={10} c={T.tx3} style={{letterSpacing:"0.06em",display:"block",marginBottom:6}}>SOURCE BREAKDOWN</Txt>
                                  <div style={{display:"flex",gap:6,flexWrap:"wrap"}}>
                                    {Object.entries(selected.sentiment.source_breakdown).map(([src,score])=>(
                                      <div key={src} style={{background:T.bg,border:`1px solid ${T.border}`,borderRadius:5,padding:"5px 10px",display:"flex",gap:6,alignItems:"center"}}>
                                        <Txt s={10} c={T.tx3}>{src}</Txt>
                                        <Txt s={11} w={700} c={(score as number)>=0?T.gr:T.rd}>{(score as number).toFixed(3)}</Txt>
                                      </div>
                                    ))}
                                  </div>
                                </div>
                              )}
                            </div>
                          ):(
                            <div style={{padding:48,textAlign:"center"}}>
                              <Txt s={12} c={T.tx3}>Click a stock to inspect</Txt>
                            </div>
                          )
                        }
                      </Card>

                      {/* Right column */}
                      <div style={{display:"flex",flexDirection:"column",gap:12}}>
                        {/* Markets */}
                        <Card>
                          <CardHeader title="Markets" icon="🌍"/>
                          {Object.entries(market).slice(0,7).map(([name,d],i,arr)=>{
                            const up=(d.change||0)>=0
                            return(
                              <div key={name} className="row" style={{display:"flex",justifyContent:"space-between",alignItems:"center",padding:"8px 14px",borderBottom:i<arr.length-1?`1px solid ${T.border2}`:"none"}}>
                                <Txt s={11} c={T.tx2}>{name}</Txt>
                                <div style={{textAlign:"right"}}>
                                  <Txt s={12} w={500}>{d.price?usd(d.price):"—"}</Txt>
                                  {d.change!=null&&<div style={{fontSize:10,color:up?T.gr:T.rd}}>{up?"▲":"▼"}{Math.abs((d.change||0)*100).toFixed(2)}%</div>}
                                </div>
                              </div>
                            )
                          })}
                        </Card>

                        {/* Signal Distribution */}
                        <Card style={{padding:"12px 14px"}}>
                          <Txt s={10} c={T.tx3} style={{letterSpacing:"0.06em",display:"block",marginBottom:10}}>SIGNAL DISTRIBUTION</Txt>
                          <div style={{display:"flex",height:6,borderRadius:3,overflow:"hidden",gap:1,marginBottom:6}}>
                            <div style={{flex:buys||1,background:T.gr}}/>
                            <div style={{flex:holds||1,background:T.am}}/>
                            <div style={{flex:sells||1,background:T.rd}}/>
                          </div>
                          <div style={{display:"flex",justifyContent:"space-between"}}>
                            <Txt s={10} c={T.gr}>Buy {buys}</Txt>
                            <Txt s={10} c={T.am}>Hold {holds}</Txt>
                            <Txt s={10} c={T.rd}>Sell {sells}</Txt>
                          </div>
                        </Card>
                      </div>
                    </div>

                    {/* Discovered tickers */}
                    <Card style={{padding:14}}>
                      <div style={{display:"flex",alignItems:"center",gap:8,marginBottom:10}}>
                        <Txt s={10} c={T.tx3}>NEWS-DRIVEN TICKERS</Txt>
                        <Txt s={10} c={T.tx3}>· {discTickers.length} from {discovery?.headline_count||0} headlines</Txt>
                      </div>
                      <div style={{display:"flex",flexWrap:"wrap",gap:6}}>
                        {discTickers.map(t=>{
                          const score=discovery?.scores?.[t]
                          const name=discovery?.company_names?.[t]
                          const s=valid.find(x=>x.ticker===t)
                          const sc=(SIG_STYLE[s?.signal||"HOLD"]||SIG_STYLE.HOLD).c
                          return(
                            <motion.div key={t} whileHover={{scale:1.04}} onClick={()=>{if(s)setSelected(s)}}
                              style={{background:T.card,border:`1px solid ${T.border}`,borderRadius:5,padding:"4px 10px",cursor:s?"pointer":"default",display:"flex",flexDirection:"column"}}>
                              <Txt s={11} w={600} c={sc}>{t}{score!=null?` ·${score.toFixed(0)}`:""}</Txt>
                              {name&&name!==t&&<Txt s={8} c={T.tx3}>{name}</Txt>}
                            </motion.div>
                          )
                        })}
                      </div>
                    </Card>
                  </>
                )}

                {/* ════ HEATMAP ════ */}
                {tab==="Heatmap"&&(
                  <div style={{display:"flex",flexDirection:"column",gap:12}}>
                    <div style={{display:"flex",alignItems:"center",justifyContent:"space-between"}}>
                      <div>
                        <Txt s={16} w={700}>Sector Heatmap</Txt>
                        <Txt s={11} c={T.tx3} style={{display:"block",marginTop:2}}>
                          {Object.values(sectors).flat().length} stocks across {Object.keys(sectors).filter(s=>s!=="Unknown").length} sectors
                        </Txt>
                      </div>
                      <Txt s={11} c={T.tx3}>{new Date().toLocaleString("en-US",{month:"short",day:"numeric",year:"numeric",hour:"2-digit",minute:"2-digit"})}</Txt>
                    </div>
                    {analysisLoading
                      ?<Card><SectionSkeleton lines={8}/></Card>
                      :Object.keys(sectors).length===0
                        ?<Card style={{padding:48,textAlign:"center"}}><Txt s={12} c={T.tx3}>No sector data available</Txt></Card>
                        :<Card style={{padding:14}}>
                          <Heatmap sectors={sectors} onSelect={setSelected} selected={selected}/>
                          {selected&&(
                            <motion.div initial={{opacity:0,y:6}} animate={{opacity:1,y:0}}
                              style={{marginTop:10,background:T.card,border:`1px solid ${T.border}`,borderRadius:8,padding:"12px 16px",display:"flex",alignItems:"center",gap:20,flexWrap:"wrap"}}>
                              <div>
                                <Txt s={15} w={700}>{selected.ticker}</Txt>
                                {selected.company_name&&selected.company_name!==selected.ticker&&<Txt s={11} c={T.tx2} style={{display:"block",marginTop:1}}>{selected.company_name}</Txt>}
                              </div>
                              <Signal sig={selected.signal}/>
                              {selected.forecast&&<>
                                <div><Txt s={9} c={T.tx3} style={{letterSpacing:"0.06em",display:"block",marginBottom:2}}>RETURN</Txt><ChangeTag v={selected.forecast.expected_return}/></div>
                                <div><Txt s={9} c={T.tx3} style={{letterSpacing:"0.06em",display:"block",marginBottom:2}}>PRED. PRICE</Txt><Txt s={13} w={600}>{usd(selected.forecast.predicted_price)}</Txt></div>
                                <div><Txt s={9} c={T.tx3} style={{letterSpacing:"0.06em",display:"block",marginBottom:2}}>LAST PRICE</Txt><Txt s={13} w={600} c={T.tx2}>{usd(selected.forecast.last_price)}</Txt></div>
                              </>}
                              {selected.risk&&<div><Txt s={9} c={T.tx3} style={{letterSpacing:"0.06em",display:"block",marginBottom:2}}>RISK</Txt><Txt s={12} w={600} c={(SIG_STYLE[selected.signal]||SIG_STYLE.HOLD).c}>{selected.risk.level}</Txt></div>}
                              {(selected as any).sector&&<div style={{marginLeft:"auto"}}><span style={{fontSize:11,color:T.bl,background:"rgba(76,159,255,0.1)",border:"1px solid rgba(76,159,255,0.2)",padding:"3px 10px",borderRadius:5,fontFamily:"'Inter',sans-serif"}}>{(selected as any).sector}</span></div>}
                            </motion.div>
                          )}
                        </Card>
                    }
                  </div>
                )}

                {/* ════ SIGNALS ════ */}
                {tab==="Signals"&&(
                  <div style={{display:"flex",flexDirection:"column",gap:12}}>
                    {analysisLoading?<Card><SectionSkeleton lines={6}/></Card>:<>
                      <div style={{display:"grid",gridTemplateColumns:"repeat(3,1fr)",gap:10}}>
                        {[{l:"Buy Signals",n:buys,c:T.gr,b:"rgba(35,209,96,0.08)"},{l:"Hold Signals",n:holds,c:T.am,b:"rgba(245,166,35,0.08)"},{l:"Sell Signals",n:sells,c:T.rd,b:"rgba(255,58,58,0.08)"}].map(s=>(
                          <div key={s.l} style={{background:s.b,border:`1px solid ${T.border}`,borderRadius:8,padding:"16px 18px"}}>
                            <Txt s={10} c={T.tx3} style={{letterSpacing:"0.06em",display:"block",marginBottom:6}}>{s.l.toUpperCase()}</Txt>
                            <div style={{display:"flex",justifyContent:"space-between",alignItems:"flex-end"}}>
                              <Txt s={32} w={700} c={s.c}>{s.n}</Txt>
                              <Txt s={14} c={s.c} w={600}>{((s.n/Math.max(valid.length,1))*100).toFixed(0)}%</Txt>
                            </div>
                          </div>
                        ))}
                      </div>

                      {/* Return chart */}
                      <Card>
                        <CardHeader title="Expected Return Distribution"/>
                        <div style={{padding:"14px 6px 8px",height:240}}>
                          <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={valid.slice(0,25)} margin={{left:8,right:8,top:4}}>
                              <CartesianGrid stroke={T.border2} vertical={false}/>
                              <XAxis dataKey="ticker" tick={{fill:T.tx3,fontSize:8,fontFamily:"'Inter',sans-serif"}} axisLine={false} tickLine={false}/>
                              <YAxis tick={{fill:T.tx3,fontSize:9,fontFamily:"'SF Mono',monospace"}} axisLine={false} tickLine={false} tickFormatter={(v:number)=>`${(v*100).toFixed(1)}%`}/>
                              <ReferenceLine y={0} stroke={T.border} strokeDasharray="4 4"/>
                              <Tooltip content={({active,payload,label}:any)=>{
                                if(!active||!payload?.length)return null
                                const v=payload[0].value as number;const s=valid.find(x=>x.ticker===label)
                                return<div style={{background:T.card,border:`1px solid ${T.border}`,borderRadius:6,padding:"8px 12px",fontFamily:"'Inter',sans-serif"}}>
                                  <div style={{fontWeight:600,marginBottom:2,fontSize:13}}>{label}</div>
                                  {s?.company_name&&s.company_name!==label&&<div style={{fontSize:10,color:T.tx3,marginBottom:4}}>{s.company_name}</div>}
                                  <div style={{fontSize:14,fontWeight:700,color:v>=0?T.gr:T.rd}}>{pct(v)}</div>
                                </div>
                              }}/>
                              <Bar dataKey="forecast.expected_return" radius={[3,3,0,0]} maxBarSize={24}>
                                {valid.slice(0,25).map(s=><Cell key={s.ticker} fill={s.forecast.expected_return>=0?T.gr:T.rd} opacity={0.85}/>)}
                              </Bar>
                            </BarChart>
                          </ResponsiveContainer>
                        </div>
                      </Card>

                      {/* Ranked table */}
                      <Card>
                        <CardHeader title="AI Ranked Trade Table" right={<Txt s={11} c={T.tx3}>{ranked.length} stocks</Txt>}/>
                        <div style={{display:"grid",gridTemplateColumns:"36px 1fr 80px 90px 100px 70px 80px",gap:0,padding:"8px 16px",borderBottom:`1px solid ${T.border}`}}>
                          {["#","TICKER","SIGNAL","RETURN","SENTIMENT","RISK","SCORE"].map(h=>(
                            <Txt key={h} s={9} c={T.tx3} style={{letterSpacing:"0.08em"}}>{h}</Txt>
                          ))}
                        </div>
                        <div style={{maxHeight:440,overflowY:"auto"}}>
                          {ranked.length===0?<div style={{padding:32,textAlign:"center"}}><Txt s={12} c={T.tx3}>No data</Txt></div>
                            :ranked.map((s,i)=>(
                              <motion.div key={s.ticker} initial={{opacity:0,x:-4}} animate={{opacity:1,x:0}} transition={{delay:i*0.01}}
                                className="row" onClick={()=>{const a=valid.find(x=>x.ticker===s.ticker);if(a)setSelected(a)}}
                                style={{display:"grid",gridTemplateColumns:"36px 1fr 80px 90px 100px 70px 80px",gap:0,padding:"10px 16px",alignItems:"center",borderBottom:i<ranked.length-1?`1px solid ${T.border2}`:"none",cursor:"pointer"}}>
                                <Txt s={11} c={T.tx3} w={600}>{s.rank}</Txt>
                                <div>
                                  <Txt s={13} w={700}>{s.ticker}</Txt>
                                  {s.company_name&&s.company_name!==s.ticker&&<Txt s={9} c={T.tx3} style={{display:"block",marginTop:1}}>{s.company_name.slice(0,22)}</Txt>}
                                </div>
                                <Signal sig={s.signal} size={9}/>
                                <ChangeTag v={s.expected_return}/>
                                <Txt s={10} c={T.tx3} mono>{(s.sentiment_score||0).toFixed(4)}</Txt>
                                <Txt s={10} c={(s.risk_level==="Low"?T.gr:s.risk_level==="High"?T.rd:T.am)}>{s.risk_level}</Txt>
                                <Txt s={10} c={T.am} mono>{(s.score||0).toFixed(4)}</Txt>
                              </motion.div>
                            ))
                          }
                        </div>
                      </Card>
                    </>}
                  </div>
                )}

                {/* ════ MONTE CARLO ════ */}
                {tab==="Monte Carlo"&&(
                  <div style={{display:"flex",flexDirection:"column",gap:12}}>
                    {analysisLoading?<Card><SectionSkeleton lines={5}/></Card>:<>
                      <Card style={{padding:12}}>
                        <div style={{display:"flex",alignItems:"center",gap:8,flexWrap:"wrap"}}>
                          <Txt s={11} c={T.tx3}>SELECT SYMBOL</Txt>
                          {valid.filter(s=>s.monte_carlo).map(s=>(
                            <button key={s.ticker} onClick={()=>setSelected(s)}
                              style={{fontSize:11,fontWeight:selected?.ticker===s.ticker?600:400,padding:"4px 10px",borderRadius:5,border:`1px solid ${selected?.ticker===s.ticker?T.am:T.border}`,background:selected?.ticker===s.ticker?"rgba(245,166,35,0.1)":"transparent",color:selected?.ticker===s.ticker?T.am:T.tx2,cursor:"pointer",fontFamily:"'Inter',sans-serif",transition:"all 0.1s"}}>
                              {s.ticker}
                            </button>
                          ))}
                        </div>
                      </Card>
                      {selected?.monte_carlo&&(
                        <>
                          <div style={{display:"grid",gridTemplateColumns:"repeat(3,1fr)",gap:10}}>
                            {[
                              {l:"Bear Case (5th pct)",v:usd(selected.monte_carlo.worst_case_5pct),c:T.rd,b:"rgba(255,58,58,0.08)"},
                              {l:"Expected (30D)",v:usd(selected.monte_carlo.expected_price_30d),c:T.tx,b:T.card},
                              {l:"Bull Case (95th pct)",v:usd(selected.monte_carlo.best_case_95pct),c:T.gr,b:"rgba(35,209,96,0.08)"},
                            ].map(m=>(
                              <div key={m.l} style={{background:m.b,border:`1px solid ${T.border}`,borderRadius:8,padding:"14px 16px"}}>
                                <Txt s={10} c={T.tx3} style={{letterSpacing:"0.06em",display:"block",marginBottom:8}}>{m.l.toUpperCase()}</Txt>
                                <Txt s={22} w={700} c={m.c}>{m.v}</Txt>
                              </div>
                            ))}
                          </div>
                          <Card>
                            <CardHeader title={`Monte Carlo — ${selected.ticker}${selected.company_name&&selected.company_name!==selected.ticker?" ("+selected.company_name+")":""}`}
                              right={<Txt s={10} c={T.tx3}>GBM · 1,000 paths · 30 days</Txt>}/>
                            <div style={{padding:"16px 8px 8px",height:380}}>
                              <ResponsiveContainer width="100%" height="100%">
                                <AreaChart data={mcData} margin={{left:20,right:20,top:8}}>
                                  <defs>
                                    <linearGradient id="gu" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor={T.gr} stopOpacity={0.2}/><stop offset="100%" stopColor={T.gr} stopOpacity={0}/></linearGradient>
                                    <linearGradient id="gd" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor={T.rd} stopOpacity={0.15}/><stop offset="100%" stopColor={T.rd} stopOpacity={0}/></linearGradient>
                                  </defs>
                                  <CartesianGrid stroke={T.border2} strokeDasharray="4 4"/>
                                  <XAxis dataKey="d" tick={{fill:T.tx3,fontSize:8,fontFamily:"'Inter',sans-serif"}} axisLine={false} tickLine={false}/>
                                  <YAxis tick={{fill:T.tx3,fontSize:9,fontFamily:"'SF Mono',monospace"}} axisLine={false} tickLine={false} tickFormatter={(v:number)=>`$${v.toLocaleString()}`}/>
                                  <Tooltip content={<ChartTip/>}/>
                                  <Area dataKey="hi" stroke={T.gr} strokeWidth={1.5} fill="url(#gu)" name="Upside 95th" strokeDasharray="5 3"/>
                                  <Area dataKey="mid" stroke={T.am} strokeWidth={2} fill="none" name="Expected"/>
                                  <Area dataKey="lo" stroke={T.rd} strokeWidth={1.5} fill="url(#gd)" name="Downside 5th" strokeDasharray="5 3"/>
                                </AreaChart>
                              </ResponsiveContainer>
                            </div>
                          </Card>
                        </>
                      )}
                    </>}
                  </div>
                )}

                {/* ════ NEWS ════ */}
                {tab==="News"&&(
                  <div style={{display:"flex",flexDirection:"column",gap:12}}>
                    <div style={{display:"grid",gridTemplateColumns:"repeat(3,1fr)",gap:10}}>
                      {[{l:"Total Articles",v:String(newsTotal),c:T.tx},{l:"Tickers Covered",v:String(Object.keys(newsGrouped).length),c:T.am},{l:"Sources",v:"3 · AlphaV · Finnhub · Guardian",c:T.tx3}].map(k=>(
                        <Card key={k.l} style={{padding:"12px 14px"}}>
                          <Txt s={10} c={T.tx3} style={{letterSpacing:"0.06em",display:"block",marginBottom:6}}>{k.l.toUpperCase()}</Txt>
                          <Txt s={18} w={700} c={k.c}>{k.v}</Txt>
                        </Card>
                      ))}
                    </div>
                    {/* Search + filter */}
                    <div style={{display:"flex",gap:8,alignItems:"center"}}>
                      <div style={{flex:1,display:"flex",alignItems:"center",gap:8,background:T.card,border:`1px solid ${T.border}`,borderRadius:6,padding:"8px 12px"}}>
                        <svg width="13" height="13" viewBox="0 0 13 13" fill="none"><circle cx="5.5" cy="5.5" r="4" stroke={T.tx3} strokeWidth="1.3"/><path d="M9 9L12 12" stroke={T.tx3} strokeWidth="1.3" strokeLinecap="round"/></svg>
                        <input value={newsSearch} onChange={e=>setNewsSearch(e.target.value)} placeholder="Search headlines…"
                          style={{background:"transparent",border:"none",color:T.tx,fontSize:13,flex:1,fontFamily:"'Inter',sans-serif"}}/>
                        {newsSearch&&<button onClick={()=>setNewsSearch("")} style={{background:"none",border:"none",color:T.tx3,cursor:"pointer",fontSize:13}}>✕</button>}
                      </div>
                      <div style={{display:"flex",gap:4,overflowX:"auto",maxWidth:"50%"}}>
                        <button onClick={()=>setNewsFilter("all")} style={{fontSize:11,padding:"6px 12px",borderRadius:5,border:`1px solid ${newsFilter==="all"?T.am:T.border}`,background:newsFilter==="all"?"rgba(245,166,35,0.1)":"transparent",color:newsFilter==="all"?T.am:T.tx3,cursor:"pointer",whiteSpace:"nowrap",fontFamily:"'Inter',sans-serif"}}>All</button>
                        {Object.entries(newsGrouped).map(([ticker,group])=>{
                          const c=(SIG_STYLE[group.signal||"HOLD"]||SIG_STYLE.HOLD).c
                          return<button key={ticker} onClick={()=>setNewsFilter(ticker===newsFilter?"all":ticker)}
                            style={{fontSize:11,padding:"6px 12px",borderRadius:5,border:`1px solid ${newsFilter===ticker?c:T.border}`,background:newsFilter===ticker?`${c}15`:"transparent",color:newsFilter===ticker?c:T.tx3,cursor:"pointer",whiteSpace:"nowrap",fontFamily:"'Inter',sans-serif"}}>
                            {ticker} <span style={{opacity:0.6}}>{group.articles.length}</span>
                          </button>
                        })}
                      </div>
                    </div>
                    {(newsLoading||analysisLoading)
                      ?<Card><SectionSkeleton lines={5}/></Card>
                      :filteredGroups.length===0
                        ?<Card style={{padding:48,textAlign:"center"}}><Txt s={12} c={T.tx3}>No news articles found{newsSearch?" matching your search":""}</Txt></Card>
                        :filteredGroups.map(([ticker,group])=><NewsGroup key={ticker} ticker={ticker} group={group}/>)
                    }
                  </div>
                )}

                {/* ════ THEMES ════ */}
                {tab==="Themes"&&(
                  <div style={{display:"flex",flexDirection:"column",gap:12}}>
                    {(discovery?.themes||[]).length>0&&(
                      <Card style={{padding:"14px 16px"}}>
                        <div style={{display:"flex",justifyContent:"space-between",alignItems:"center",marginBottom:12}}>
                          <Txt s={13} w={600}>Active Market Themes</Txt>
                          <Txt s={11} c={T.tx3}>{discovery?.headline_count||0} headlines scanned</Txt>
                        </div>
                        <div style={{display:"flex",flexWrap:"wrap",gap:8}}>
                          {(discovery?.themes||[]).map(t=>(
                            <span key={t} style={{fontSize:12,color:T.am,background:"rgba(245,166,35,0.1)",border:"1px solid rgba(245,166,35,0.25)",padding:"5px 12px",borderRadius:6,fontFamily:"'Inter',sans-serif"}}>{t}</span>
                          ))}
                        </div>
                      </Card>
                    )}
                    {analysisLoading?<Card><SectionSkeleton lines={4}/></Card>:(
                      <div style={{display:"grid",gridTemplateColumns:"repeat(auto-fill,minmax(260px,1fr))",gap:10}}>
                        {Object.entries(discovery?.scores||{}).sort(([,a],[,b])=>(b as number)-(a as number)).map(([ticker,score])=>{
                          const s=valid.find(x=>x.ticker===ticker)
                          const name=s?.company_name||discovery?.company_names?.[ticker]
                          const sc=(SIG_STYLE[s?.signal||"HOLD"]||SIG_STYLE.HOLD).c
                          return(
                            <motion.div key={ticker} whileHover={{y:-2}}>
                              <Card onClick={()=>{if(s){setSelected(s);setTab("Overview")}}} style={{padding:14,cursor:s?"pointer":"default"}}>
                                <div style={{display:"flex",justifyContent:"space-between",alignItems:"flex-start",marginBottom:10}}>
                                  <div>
                                    <Txt s={15} w={700}>{ticker}</Txt>
                                    {name&&name!==ticker&&<Txt s={10} c={T.tx3} style={{display:"block",marginTop:2}}>{name}</Txt>}
                                  </div>
                                  <div style={{display:"flex",gap:6,alignItems:"center"}}>
                                    {s&&<Signal sig={s.signal} size={9}/>}
                                    <Txt s={12} w={700} c={T.am}>{(score as number).toFixed(1)}</Txt>
                                  </div>
                                </div>
                                {s?.forecast?(
                                  <div style={{display:"flex",gap:16}}>
                                    <div><Txt s={9} c={T.tx3} style={{display:"block",marginBottom:2}}>Return</Txt><ChangeTag v={s.forecast.expected_return}/></div>
                                    <div><Txt s={9} c={T.tx3} style={{display:"block",marginBottom:2}}>Price</Txt><Txt s={12} w={600}>{usd(s.forecast.predicted_price)}</Txt></div>
                                    {s.risk&&<div><Txt s={9} c={T.tx3} style={{display:"block",marginBottom:2}}>Risk</Txt><Txt s={11} w={600} c={s.risk.level==="Low"?T.gr:s.risk.level==="High"?T.rd:T.am}>{s.risk.level}</Txt></div>}
                                  </div>
                                ):<Txt s={10} c={T.tx3}>Pending analysis</Txt>}
                              </Card>
                            </motion.div>
                          )
                        })}
                      </div>
                    )}
                  </div>
                )}

                {/* ════ PORTFOLIO ════ */}
                {tab==="Portfolio"&&(
                  <div style={{display:"flex",flexDirection:"column",gap:12}}>
                    <div style={{display:"grid",gridTemplateColumns:"repeat(4,1fr)",gap:10}}>
                      {[
                        {l:"Positions",v:analysisLoading?"—":String(Object.keys(pf).length),c:T.tx},
                        {l:"Avg Sentiment",v:analysisLoading?"—":(valid.reduce((a,s)=>a+s.sentiment_score,0)/(valid.length||1)).toFixed(3),c:T.gr},
                        {l:"Bull / Bear",v:analysisLoading?"—":`${buys} / ${sells}`,c:T.am},
                        {l:"Sources",v:"3",c:T.tx3},
                      ].map((k,i)=>(
                        <motion.div key={k.l} initial={{opacity:0,y:8}} animate={{opacity:1,y:0}} transition={{delay:i*0.05}}>
                          <Card style={{padding:"14px 16px"}}>
                            <Txt s={10} c={T.tx3} style={{letterSpacing:"0.06em",display:"block",marginBottom:6}}>{k.l.toUpperCase()}</Txt>
                            <Txt s={22} w={700} c={k.c}>{k.v}</Txt>
                          </Card>
                        </motion.div>
                      ))}
                    </div>
                    {analysisLoading?<Card><SectionSkeleton lines={5}/></Card>:<>
                      <Card>
                        <CardHeader title="Portfolio Weights" right={<Txt s={10} c={T.tx3}>Long-only optimization</Txt>}/>
                        <div style={{padding:"14px 16px",display:"flex",flexDirection:"column",gap:10}}>
                          {Object.keys(pf).length===0
                            ?<Txt s={12} c={T.tx3}>No positive-return stocks to allocate</Txt>
                            :Object.entries(pf).sort(([,a],[,b])=>b-a).map(([ticker,weight],i)=>{
                              const stock=valid.find(s=>s.ticker===ticker)
                              return(
                                <div key={ticker} style={{display:"flex",alignItems:"center",gap:12}}>
                                  <div style={{width:60,flexShrink:0}}>
                                    <Txt s={12} w={700}>{ticker}</Txt>
                                    {stock?.company_name&&stock.company_name!==ticker&&<Txt s={8} c={T.tx3} style={{display:"block",marginTop:1}}>{stock.company_name.slice(0,16)}</Txt>}
                                  </div>
                                  {stock&&<Signal sig={stock.signal} size={9}/>}
                                  <div style={{flex:1,height:4,background:T.border2,borderRadius:2,overflow:"hidden"}}>
                                    <motion.div initial={{width:0}} animate={{width:`${(weight*100).toFixed(1)}%`}} transition={{delay:i*0.05,duration:0.8,ease:"easeOut"}}
                                      style={{height:"100%",background:T.gr,borderRadius:2,opacity:0.9}}/>
                                  </div>
                                  <Txt s={12} w={700} c={T.am}>{(weight*100).toFixed(1)}%</Txt>
                                </div>
                              )
                            })
                          }
                        </div>
                      </Card>
                      <div style={{display:"grid",gridTemplateColumns:"repeat(auto-fill,minmax(150px,1fr))",gap:8}}>
                        {Object.entries(pf).sort(([,a],[,b])=>b-a).map(([ticker,weight],i)=>{
                          const stock=valid.find(s=>s.ticker===ticker)
                          return(
                            <motion.div key={ticker} initial={{opacity:0,scale:0.95}} animate={{opacity:1,scale:1}} transition={{delay:i*0.04}}>
                              <Card onClick={()=>{const s=valid.find(x=>x.ticker===ticker);if(s)setSelected(s)}}
                                style={{padding:14,textAlign:"center",cursor:"pointer"}}>
                                <Txt s={13} w={700} style={{display:"block",marginBottom:2}}>{ticker}</Txt>
                                {stock?.company_name&&stock.company_name!==ticker&&<Txt s={8} c={T.tx3} style={{display:"block",marginBottom:8}}>{stock.company_name.slice(0,16)}</Txt>}
                                <Txt s={24} w={700} c={T.am} style={{display:"block",marginBottom:8}}>{(weight*100).toFixed(1)}%</Txt>
                                {stock&&<Signal sig={stock.signal} size={9}/>}
                              </Card>
                            </motion.div>
                          )
                        })}
                      </div>
                    </>}
                  </div>
                )}

              </motion.div>
            </AnimatePresence>
          </main>
        </div>
      </div>
    </>
  )
}