// MathJax 3 逐式渲染 GitHub Markdown 文档，忽略命令示例、行内代码和原样归档的用户协议。
const fs = require('fs')
const path = require('path')
const {mathjax} = require('mathjax-full/js/mathjax.js')
const {TeX} = require('mathjax-full/js/input/tex.js')
const {SVG} = require('mathjax-full/js/output/svg.js')
const {AllPackages} = require('mathjax-full/js/input/tex/AllPackages.js')
const {liteAdaptor} = require('mathjax-full/js/adaptors/liteAdaptor.js')
const {RegisterHTMLHandler} = require('mathjax-full/js/handlers/html.js')
const adaptor = liteAdaptor()
RegisterHTMLHandler(adaptor)
const tex = new TeX({packages:AllPackages.filter(x=>!['noerrors','noundefined'].includes(x)),
                     formatError:(_,e)=>{throw e}})
const doc = mathjax.document('', {InputJax:tex, OutputJax:new SVG({fontCache:'none'})})
const root = path.resolve(__dirname,'../../code/v118')
const dirs = [__dirname, ...fs.readdirSync(root).map(x=>path.join(root,x))]
let n=0
for(const dir of dirs){
    for(const file of fs.readdirSync(dir).filter(x=>x.endsWith('.md')&&x!=='协议.md')) {
        const content = fs.readFileSync(path.join(dir,file),'utf8')
        if (/[\u0000-\u0008\u000b\u000c\u000e-\u001f\ufffd]/.test(content)) throw Error(file)
        let m=0
        const tail=content.replace(/```[\s\S]*?```|`[^`\n]*`/g,'')
          .replace(/\$\$([\s\S]*?)\$\$|\$([^\n$]+)\$/g,(_,block,inline)=>{
              const eq=block||inline
              const out=adaptor.outerHTML(doc.convert(eq,{display:!!block}))
              if(!out.includes('<svg') || /merror|data-mjx-error/.test(out)) throw Error(eq)
              m++
              return ''
          })
        if(tail.includes('$')) throw Error('unmatched delimiter '+file)
        n+=m
        console.log(file,m)
    }
}
if(n<1) throw Error('No equations')
console.log('MathJax PASS',n)
