import {chromium} from "playwright"
import assert from "node:assert/strict"
const base=process.env.HALO_TEST_URL||"http://127.0.0.1:8766"
const browser=await chromium.launch({channel:"chrome"})
try {
const op=await browser.newPage({viewport:{width:1920,height:1080}})
const tv=await browser.newPage()
const api=op.request
const url=base+"/api/v1/halo"
const audio=await api.post(url+"/speak",{data:{id:crypto.randomUUID(),text:"小盖，帮我拿一个蓝色小牛和一个黄色小鸡。"},timeout:90000})
assert(audio.ok())
const asr=await api.post(url+"/asr",{data:await audio.body()})
const {text}=await asr.json()
console.log("ASR",text)
assert(text.includes("蓝色小牛")&&text.includes("黄色小鸡"))
await op.goto(base+"/operator?halo")
await tv.goto(base+"/display?halo")
await op.locator("textarea").fill(text)
await op.getByText("提交",{exact:true}).click()
await op.getByText(/REVIEW|CLARIFY/).waitFor()
if((await (await api.get(url)).json()).turn.status==="clarify"){
 console.log("CLARIFY manual transcript correction")
 await op.locator("textarea").fill("小盖帮我拿一个蓝色小牛和一个黄色小鸡")
 await op.getByText("提交",{exact:true}).click()
}
await op.getByText("确认任务",{exact:true}).click()
await tv.getByText("RUNNING",{exact:false}).waitFor()
await tv.reload()
for(let i=0;i<150;i++){
 const {turn}=await(await api.get(url)).json()
 if(i%5===0)console.log(turn.status,turn.results.length,turn.active?.id)
 if(turn.status!=="running"){assert.equal(turn.status,"complete");assert.equal(turn.results.length,4);break}
 await new Promise(r=>setTimeout(r,2500))
}
await tv.locator("article").nth(3).waitFor()
for(const [p,title] of [[op,"operator"],[tv,"display"]]){
 for(const width of [1920,2560,3840]){
 await p.setViewportSize({width,height:width*9/16})
 await p.screenshot({path:"../docs/halo-"+title+width+".png"})
 assert(await p.locator(".halo2").evaluate(e=>e.scrollWidth<=e.clientWidth))
 }}
console.log("PASS HALO")
}finally{await browser.close()}



