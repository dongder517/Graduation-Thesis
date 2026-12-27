// 对 Markdown 源码中的每个公式单独渲染，不执行文档中的命令。
const path=require("path"), fs=require("fs")
const {mathjax}=require("mathjax-full/js/mathjax.js")
const {TeX}=require("mathjax-full/js/input/tex.js")
const {SVG}=require("mathjax-full/js/output/svg.js")
const {AllPackages}=require("mathjax-full/js/input/tex/AllPackages.js")
const {liteAdaptor}=require("mathjax-full/js/adaptors/liteAdaptor.js")
const {RegisterHTMLHandler}=require("mathjax-full/js/handlers/html.js")
const a=liteAdaptor()
RegisterHTMLHandler(a)
const t=new TeX({packages:AllPackages.filter(x=>!["noerrors","noundefined"].includes(x)),formatError:(_,e)=>{throw e}})
const d=mathjax.document("",{InputJax:t,OutputJax:new SVG({fontCache:'none'})})
const v=path.resolve(__dirname,"../../code/v120")
let count=0
for (const dir of [__dirname,...fs.readdirSync(v).map(x=>path.join(v,x))]){
    for(const name of fs.readdirSync(dir).filter(x=>x.endsWith(".md"))){
        let n=0
        const body=fs.readFileSync(path.join(dir,name),'utf8')
        if(/[\x00-\x08\x0b\x0c\x0e-\x1f\ufffd]/.test(body)) throw Error(name)
        const rest=body.replace(/```[\s\S]*?```|`[^`\n]*`/g,'')
          .replace(/\$\$([\s\S]*?)\$\$|\$([^\n$]+)\$/g,(_,block,inline)=>{
              const result=a.outerHTML(d.convert(block||inline,{display:!!block}))
              if(!result.includes("<svg") || result.includes("merror")) throw Error(block||inline)
              n++
              return ""
          })
        if(rest.includes('$')) throw Error(name)
        count+=n
        console.log(name,n)
    }
}
console.log("MathJax verified",count)
