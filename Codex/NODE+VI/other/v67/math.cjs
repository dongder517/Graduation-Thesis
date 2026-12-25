// Use mathjax-full@3.2.2 for GitHub-style dollar-delimited mathematics.
const fs = require("fs")
const {mathjax} = require("mathjax-full/js/mathjax.js")
const {TeX} = require("mathjax-full/js/input/tex.js")
const {AllPackages} = require("mathjax-full/js/input/tex/AllPackages.js")
const {SVG} = require("mathjax-full/js/output/svg.js")
const {liteAdaptor} = require("mathjax-full/js/adaptors/liteAdaptor.js")
const {RegisterHTMLHandler} = require("mathjax-full/js/handlers/html.js")
const adaptor = liteAdaptor()
RegisterHTMLHandler(adaptor)
const tex = new TeX({packages: AllPackages.filter(p=>!["noerrors","noundefined"].includes(p)),
                    formatError: (_jax, err) => {throw Error(err.message)}})
const doc = mathjax.document("", {InputJax:tex,OutputJax:new SVG({fontCache:"none"})})
let count=0
for (const path of process.argv.slice(2)) {
    const s = fs.readFileSync(path,"utf8")
    if (/[\uFFFD\u0000-\u0008\u000b\u000c\u000e-\u001f]/u.test(s)) throw Error(path)
    const rest = s.replace(/\$\$([\s\S]*?)\$\$|\$([^\n$]+)\$/g, (_,block,inline)=>{
        const code = (block||inline).trim()
        const node = doc.convert(code,{display:block!==undefined})
        const html = adaptor.outerHTML(node)
        if (!html.includes("<svg") || html.includes("merror")) throw Error(code)
        count++
        return ""
    })
    if(rest.includes("$")) throw Error("unpaired math delimiter "+path)
}
console.log("MathJax SVG PASS",process.argv.length-2,"files", count, "expressions")
