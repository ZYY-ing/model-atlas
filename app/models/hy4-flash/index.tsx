import { useState } from "react";
import katex from "katex";
import type { ModelDefinition } from "../registry";
import content from "./content.json";
import "./layout.css";

function FlashView() {
  const [moduleId,setModule]=useState("overview");
  const [selected,setSelected]=useState<string|null>(null);
  const [tab,setTab]=useState("io");
  const module=content.modules.find(m=>m.id===moduleId)!;
  const node=module.nodes.find(n=>n.id===selected);
  const url=new URL(`models/hy4-flash/diagrams/${moduleId}.html`,document.baseURI).href;
  return <div className="flash-workbench">
    <section className="flash-main">
      <nav aria-label="HY4-Flash 模块">{content.modules.map(m=><button key={m.id} aria-pressed={m.id===moduleId} onClick={()=>{setModule(m.id);setSelected(null);setTab("io");}}>{m.title}</button>)}</nav>
      <header><h1>{module.title}</h1><p>{module.description}</p><small>固定 vLLM {content.configSummary.sha.slice(0,8)} · FP8 多模态 checkpoint · 概念数据流与执行边界见各 OP</small></header>
      <section className="flash-ops" aria-label="选择 OP 查看详情"><h2>OP 详情</h2><p>选择 OP 查看右侧说明；下方图示支持独立聚焦、缩放和主题切换。</p>{module.nodes.map(n=><button key={n.id} aria-pressed={node?.id===n.id} onClick={()=>{setSelected(n.id);setTab("io");}}>{n.title}</button>)}</section>
      <div className="flash-diagram"><a href={url} target="_blank" rel="noreferrer">在新窗口探索完整图示 ↗</a><iframe key={url} src={url} title={`HY4-Flash ${module.title} 架构图`} /></div>
    </section>
    <aside className="flash-details">{node?<>
      <header><small>{module.title}</small><h2>{node.title}</h2><p>{node.io}</p></header>
      <nav aria-label="OP详情页签">{[["io","I/O + 权重"],["formula","公式"],["code","代码"]].map(([id,label])=><button key={id} aria-pressed={tab===id} onClick={()=>setTab(id)}>{label}</button>)}</nav>
      <div className="flash-detail-body">{tab==="io"?<><h3>数据与设计目的</h3><p>{node.purpose}</p><h3>Checkpoint 权重索引</h3><p>以下为固定 checkpoint 的真实名称与分片；维度由配置和代码推导，未读取全部权重数值。</p>{node.weight.length?node.weight.map(([key,shard])=><article key={key}><code>{key}</code><p>{shard}</p></article>):<p>此节点是无独立可训练权重的运行时逻辑、残差合并或依赖关系；子算子的权重见对应 OP。</p>}</>:tab==="formula"?<><h3>计算公式</h3><div className="flash-equation" dangerouslySetInnerHTML={{__html:katex.renderToString(node.formula,{displayMode:true,throwOnError:false,strict:"ignore"})}}/><details className="flash-notation"><summary>通用轴、矩阵与函数约定</summary><p>{content.notation.convention}</p>{content.notation.terms.map(t=><p key={t}>{t}</p>)}</details><h3>本 OP 符号与参数</h3>{node.terms.map(t=><p className="flash-term" key={t}>{t}</p>)}<p>图中路径是数学解释；投影融合、分页访问及是否物化中间张量以固定源码分支为准。</p></>:<><a href={node.source.url} target="_blank" rel="noreferrer">{node.source.symbol} · 固定源码 ↗</a><p>下方为该符号附近的固定源码摘录；完整依赖见以下链接。NVIDIA实现与Ascend教程分别标注。</p>{node.references.map(r=><p key={r.url}><a href={r.url} target="_blank" rel="noreferrer">{r.symbol} ↗</a></p>)}<pre><code>{node.source.code}</code></pre></>}</div>
    </>:<div className="flash-empty"><h2>选择 OP 查看详情</h2><p>42层：12 DSA / 30 SWA；L0 Dense，41层 latent MoE。Engram配置层号为1-based；Engram在指定decoder内部插入。</p><p>Ascend教程仅验证950DT；本页面解释实现与配置，未执行模型部署或性能测试。</p><a href={`https://github.com/vllm-project/vllm-ascend/blob/${content.configSummary.ascend}/docs/source/tutorials/models/HY4-Flash.md`} target="_blank" rel="noreferrer">固定 Ascend 教程 ↗</a></div>}</aside>
  </div>;
}
export const hy4Flash: ModelDefinition={id:"hy4-flash",name:"HY4-Flash",resources:[
  {label:"CODE",description:`vLLM ${content.configSummary.sha.slice(0,8)}`,url:`https://github.com/vllm-project/vllm/tree/${content.configSummary.sha}/vllm/models/hy_v4_flash`},
  {label:"WEIGHTS",description:"Hy4-flash-FP8",url:`https://huggingface.co/tencent/Hy4-flash-FP8/tree/${content.configSummary.hf}`},
  {label:"CONFIG",description:"固定多模态配置",url:`https://huggingface.co/tencent/Hy4-flash-FP8/blob/${content.configSummary.hf}/config.json`},
  {label:"ASCEND",description:"950DT / 实验性",url:`https://github.com/vllm-project/vllm-ascend/blob/${content.configSummary.ascend}/docs/source/tutorials/models/HY4-Flash.md`},
],facts:[{value:"42",label:"语言主干层"},{value:"12 / 30",label:"DSA / SWA"},{value:"512 →16",label:"routed experts"},{value:"5",label:"DFly草稿层"}],View:FlashView};
