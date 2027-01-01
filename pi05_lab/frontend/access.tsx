import React,{useEffect,useState} from 'react'
import {notify,req,post,refresh,useQuery} from './shared'
export const roles={admin:'管理员',trainer:'训练与发布',reviewer:'审核员',viewer:'只读'}
export function Gate({children}){
 const [me,set]=useState<any>(),[err,error]=useState(''),[name,n]=useState(''),[password,p]=useState('')
 useEffect(()=>{const poll=()=>req('access/me').then(set).catch(e=>error(String(e)));poll();const t=setInterval(poll,30000);return()=>clearInterval(t)},[])
 if(me?.id)return children(me)
 return <div className="st-login"><section><h2>PI0.5 LAB</h2>{me?<form onSubmit={async e=>{e.preventDefault();try{set(await post('access/login',{name,password}));p('');error('')}catch(e){error(String(e))}}}>
 <p>请使用 LAB 成员账号登录</p><input required autoComplete="username" placeholder="成员名称" value={name} onChange={e=>n(e.target.value)}/><input required type="password" autoComplete="current-password" placeholder="LAB 口令" value={password} onChange={e=>p(e.target.value)}/><button className="primary">登录</button></form>:<p>连接训练节点…</p>}{err&&<p>{err}</p>}</section></div>
}
export function Members({me}){
 const members=useQuery('access/members'),[name,n]=useState(''),[password,p]=useState(''),[role,r]=useState('admin')
 const save=async (item)=>{await post('access/members',item);p('');n('');refresh();notify('已更新账号');if(me.local)location.reload()}
 return <section><h3>成员与权限</h3><p>{me.local?'当前为 SSH 隧道单人模式。创建第一位管理员后，全站启用账号登录。请另设 LAB 专用口令。':'审核员可以标注和审核。训练员可以发布数据和启动训练。管理员管理所有权限。'}</p>
 <form className="row" onSubmit={e=>{e.preventDefault();if(window.confirm('确认创建或更新 '+name+' 的角色与口令？'))save({name,password,role})}}>
 <input placeholder="成员名称" required value={name} onChange={e=>n(e.target.value)}/><select disabled={me.local} value={role} onChange={e=>r(e.target.value)}>{Object.entries(roles).map(([k,v])=><option key={k} value={k}>{v}</option>)}</select><input type="password" required minLength={12} autoComplete="new-password" placeholder="新口令 · 至少 12 位" value={password} onChange={e=>p(e.target.value)}/><button className="primary">保存成员</button></form>
 {members.map(m=><div key={m.id} className="entry"><b>{m.id}</b>{roles[m.role]}<button disabled={m.id===me.id} onClick={()=>save({name:m.id,role:m.role,enabled:!m.enabled})}>{m.enabled?'停用':'启用'}</button></div>)}</section>
}
