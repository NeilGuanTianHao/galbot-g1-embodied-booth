import {chromium} from "playwright"
import assert from "node:assert/strict"
const browser=await chromium.launch({channel:"chrome"})
try{
const pages=await Promise.all(["operator","display"].map(async name=>{
 const p=await browser.newPage({viewport:{width:1920,height:1080}})
 p.on("pageerror",e=>console.error(e.message))
 await p.goto("http://127.0.0.1:8765/"+name+"?halo")
 await p.locator(".onair").waitFor({timeout:24000})
 return p
}))
await pages[0].waitForTimeout(2800)
for(const p of pages){
 console.log(p.url(),await p.locator(".onair").innerText())
 const counts=await p.locator(".g1grid canvas").evaluateAll(cs=>cs.map(c=>new Set(c.getContext("2d").getImageData(100,100,300,200).data).size))
 console.log(counts)
 assert(counts.length===3&&counts.every(n=>n>12))
}
const p=pages[0]
await p.locator(".g1grid button").nth(1).click()
assert.equal(await p.locator(".g1grid button:visible").count(),1)
await p.getByText(/三路同屏/).click()
assert.equal(await p.locator(".g1grid button:visible").count(),3)
await p.getByText(/暂停 · Pause/).click()
await p.locator(".videobar span").getByText(/PAUSED/).count()
assert.equal(await p.locator(".g1grid canvas").first().evaluate(c=>c.getContext("2d").getImageData(200,200,1,1).data[3]),0)
await p.getByText(/连接 · Start/).click()
await p.locator(".onair").waitFor()
console.log("PASS")
}finally{await browser.close()}
