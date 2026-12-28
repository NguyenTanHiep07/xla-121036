'use strict'
const $ = id => document.getElementById(id)
const paths = {
  scan:'M8 3H5a2 2 0 0 0-2 2v3m13-5h3a2 2 0 0 1 2 2v3M3 16v3a2 2 0 0 0 2 2h3m8 0h3a2 2 0 0 0 2-2v-3M3 12h18',
  book:'M12 6c-3-2-6-2-10-1v14c4-1 7-1 10 1 3-2 6-2 10-1V5c-4-1-7-1-10 1v14',
  check:'M8 5H5v16h14V5h-3M9 3h6v4H9ZM8.5 13l2.5 2.5 5-5',
  chip:'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
  down:'M6 9l6 6 6-6', help:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9a3 3 0 1 1 4.5 2.6c-1 .5-1.5 1-1.5 2.4m0 3h.01',
  upload:'M12 16V3m-5 5 5-5 5 5M3 15v4a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-4',
  save:'M12 3v12m-5-5 5 5 5-5M3 16v3a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-3',
  lock:'M5 10h14v11H5zM8 10V7a4 4 0 0 1 8 0v3m-4 5v2', x:'M6 6l12 12M18 6 6 18',
  plus:'M5 12h14M12 5v14', arrow:'M5 12h14m-6-6 6 6-6 6', out:'M19 12H5m6-6-6 6 6 6',
  search:'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0m-2 5 6 6',
  reload:'M20 10a8 8 0 1 0-1 7M20 4v6h-6',copy:'M9 9h11v12H9zM15 5V3H4v12h1'
}
const icon = k => '<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.8"><path d="'+paths[k]+'"/></svg>'
document.querySelectorAll('[data-i]').forEach(el => el.innerHTML = icon(el.dataset.i))
const esc = x => String(x ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))
const pct = n => (100*n).toFixed(1).replace('.',',')+'%'
let cfg, timer, generation=0, readings=[], group='trong', page=1, request=0
function notify(message) {
  const el = $('dialog').open ? $('formError') : $('toast')
  if (!el) return
  el.textContent = message
  el.hidden = false
  clearTimeout(timer)
  timer = setTimeout(()=>el.hidden=true,4000)
}
async function api(url,body) {
  const opts = body ? {method:'POST',headers:{'X-Noi-Bo':'1'},body} : {}
  const r = await fetch('/api/'+url,opts)
  const d = await r.json()
  if (!r.ok) throw Error(d.loi || 'Lỗi xử lý')
  return d
}
function modal(title,html,big=false){
  $('modalTitle').textContent=title
  $('body').innerHTML=html+'<p id="formError" class="danger" role="alert" hidden></p>'
  $('dialog').classList.toggle('big',big)
  $('dialog').showModal()
}
$('close').onclick=()=>$('dialog').close()
$('dialog').onclose=()=>$('body').replaceChildren()
$('help').onclick=()=>modal('Hướng dẫn sử dụng',
  '<h3>Nhận diện</h3><p>Chọn một hoặc nhiều ảnh, kéo thả hoặc dán từ bộ nhớ tạm. Chọn mô hình trước khi tải ảnh. Bấm vào ảnh kết quả để phóng to. Các bản OCR v3, v4 và v5 là bản thử nghiệm. Với ảnh ghép lưới đều, chọn Ảnh ghép 6 × 6 trước khi tải. Ảnh chỉ có biển rời sẽ không được ghi nhận là xe.</p>'+
  '<br><h3>Sổ xe vào ra</h3><p>Ảnh thử không tự thêm vào sổ. Dùng “Ghi lượt xe” để nhập tay. Dùng cùng một số vé khi xe không có biển. Mở “Cần duyệt” để xác nhận kết quả từ camera.</p>'+
  '<p>Thư mục sổ hiện tại: '+esc(cfg?.so)+'</p>')
function badge(n){
  $('badge').hidden=!n
  $('badge').textContent=n
}
async function init(){
  cfg = await api('cau-hinh')
  $('connect').className='good'
  $('connect').textContent='Chạy cục bộ'
  badge(cfg.cho)
  for (const key of cfg.models) $('model').add(new Option(key==='Mặc định'?'OCR gốc':key,key))
  $('samples').hidden=!cfg.mau
  const names=['Ô tô đỏ','Xe máy','Góc nghiêng','Ô tô trắng','Đèn pha']
  for(let i=0;i<cfg.mau;i++){
    const el = document.createElement('button')
    el.innerHTML='<img alt="" src="/api/mau?i='+i+'"><span>'+names[i]+icon('arrow')+'</span>'
    el.onclick=async()=>{
      try{
        const r=await fetch('/api/mau?i='+i)
        if(!r.ok) throw Error('Không tải được ảnh mẫu.')
        run([new File([await r.blob()],names[i]+'.jpg',{type:'image/jpeg'})],1)
      }catch(e){notify(e.message)}
    }
    $('gallery').append(el)
  }
  route(location.hash.slice(1))
}
function reset(){
  generation++
  $('results').hidden=true
  $('drop').hidden=false
  $('list').replaceChildren()
  $('layout').disabled=$('model').disabled=false
  readings=[]
}
$('clear').onclick=reset
$('pick').onclick=$('again').onclick=()=>$('files').click()
$('files').onchange=e=>{run([...e.target.files]);e.target.value=''}
document.addEventListener('dragover',e=>{e.preventDefault();$('drop').classList.add('drag')})
document.addEventListener('dragleave',e=>{if(!e.relatedTarget)$('drop').classList.remove('drag')})
document.addEventListener('drop',e=>{
  e.preventDefault()
  $('drop').classList.remove('drag')
  if(!$('doc').hidden && !$('dialog').open)run([...e.dataTransfer.files])
})
document.addEventListener('paste', e=>{
  if(!$('doc').hidden && !$('dialog').open && e.clipboardData.files.length)run([...e.clipboardData.files])
})
async function splitGrid(file,n){
  if(file.size>50*1024*1024)throw Error('Ảnh vượt quá 50 MB.')
  const img=await createImageBitmap(file,{colorSpaceConversion:"none"})
  const c=document.createElement('canvas'), parts=[]
  try{
    if(img.width*img.height>40000000 || Math.min(img.width,img.height)<n)
      throw Error('Kích thước ảnh không phù hợp để tách ô.')
    for(let y=0;y<n;y++)for(let x=0;x<n;x++){
      const left=Math.round(x*img.width/n), top=Math.round(y*img.height/n)
      c.width=Math.round((x+1)*img.width/n)-left
      c.height=Math.round((y+1)*img.height/n)-top
      c.getContext('2d').drawImage(img,-left,-top)
      const data=await new Promise(resolve=>c.toBlob(resolve,'image/png'))
      if(!data)throw Error('Không tách được ô ảnh.')
      parts.push(new File([data],file.name+' · Hàng '+(y+1)+' ô '+(x+1)+'.png',{type:'image/png'}))
    }
    return parts
  }finally{img.close()}
}
async function run(files,n=Number($('layout').value)){
  if(!files.length || !cfg)return
  reset()
  const id=generation, model=$('model').value
  $('drop').hidden=true
  $('results').hidden=false
  $('download').disabled=true
  $('layout').disabled=$('model').disabled=true
  if($('doc').getBoundingClientRect().top<0)window.scrollTo(0,0)
  if(n>1){
    $('progress').textContent='Đang tách ảnh ghép…'
    try{
      const parts=[]
      for(const file of files){
        parts.push(...await splitGrid(file,n))
        if(id!==generation)return
      }
      files=parts
    }catch(e){
      if(id===generation){reset();notify(e.message)}
      return
    }
  }
  let failed=0
  for(const [i,file] of files.entries()){
    $('progress').textContent='Đang xử lý '+(i+1)+' / '+files.length+' ảnh…'
    const box=document.createElement('div')
    box.className='result'
    box.innerHTML='<div class="loading">Đang đọc '+esc(file.name)+'…</div>'
    $('list').append(box)
    try{
      if(file.size>50*1024*1024)throw Error('Ảnh vượt quá 50 MB.')
      const d=await api('doc?model='+encodeURIComponent(model),file)
      if(id!==generation)return
      await render(box,d,file.name,model,id)
    }catch(e){
      failed++
      box.innerHTML='<div class="loading danger">'+esc(file.name)+' · '+esc(e.message)+'</div>'
    }
    if(id!==generation)return
  }
  $('layout').disabled=$('model').disabled=false
  $('progress').textContent=files.length+' ảnh · '+readings.filter(r=>r[1]).length+' biển đã đọc'+(failed?' · '+failed+' lỗi':'')
  $('download').disabled=!readings.length
}
async function render(box,d,name,model,id){
  const img=new Image()
  img.src=d.anh
  await img.decode()
  if(id!==generation)return
  const good=d.bien.filter(b=>b.xe),bad=d.bien.filter(b=>!b.xe)
  box.innerHTML='<div class="row"><strong>'+esc(name)+'</strong><small>'+esc(model)+' · '+d.ms+' ms</small></div>'+
    '<div class="split"><div class="preview"><canvas aria-label="Xem ảnh nhận diện" tabindex="0" role="button"></canvas></div><div class="info"></div></div>'
  const canvas=box.querySelector('canvas'), info=box.querySelector('.info')
  canvas.width=img.width;canvas.height=img.height
  const ctx=canvas.getContext('2d')
  ctx.drawImage(img,0,0)
  function draw([x,y,r,b],color){
    ctx.lineWidth=Math.max(2,img.width/360)
    ctx.strokeStyle=color
    ctx.strokeRect(x,y,r-x,b-y)
  }
  for(const v of d.xe_khac)draw(v.hop,'#68b8ff')
  for(const b of good)draw(b.xe,'#68b8ff')
  for(const b of d.bien)draw(b.hop,b.xe?'#1affb0':'#ff6f51')
  canvas.onclick=()=>modal(name,'<img alt="Kết quả" src="'+canvas.toDataURL('image/jpeg',.95)+'">',true)
  canvas.onkeydown=e=>{if(e.key==='Enter')canvas.click()}
  if(!good.length&&!d.xe_khac.length){
    readings.push([name,'','','','','','Chưa thấy xe'])
    info.innerHTML='<h3>Chưa phát hiện xe</h3><p>Thử ảnh thấy rõ cả thân xe và biển số.</p>'
  }
  for(const b of good){
    const small=b.hop[2]-b.hop[0]<100
    const label=!b.chac?'Cần kiểm tra':small?'Biển nhỏ · Kiểm tra lại':'Đã đọc'
    readings.push([name,b.chu,b.loai,pct(b.diem_xe),pct(b.diem),pct(b.doc),label])
    const art=document.createElement('article')
    art.innerHTML='<img src="'+b.cat+'" alt="Ảnh cắt biển số"><div class="line"><b class="plate">'+esc(b.chu||'Chưa xác nhận')+'</b>'+
      '<button class="icon" title="Sao chép" aria-label="Sao chép">'+icon('copy')+'</button></div>'+
      '<div class="row"><span>'+esc((b.diem_xe<.5?'Có thể là ':'')+b.loai)+'</span><strong class="tag '+(b.chac&&!small?'':'warn')+'">'+label+'</strong></div>'+
      '<div class="row"><small>Điểm loại xe</small><b>'+pct(b.diem_xe)+'</b></div>'+
      '<div class="row"><small>Điểm tìm biển</small><b>'+pct(b.diem)+'</b></div>'+
      '<div class="row"><small>Điểm ký tự thấp nhất</small><b>'+pct(b.doc)+'</b></div>'+
      '<button class="primary">'+icon('plus')+'Ghi lượt xe</button>'
    art.querySelector('.icon').hidden=!b.chu
    art.querySelector('.icon').onclick=()=>navigator.clipboard.writeText(b.chu).then(()=>notify('Đã sao chép biển số.'),()=>notify('Không thể sao chép.'))
    art.querySelector('.primary').onclick=()=>manual(b.chu,Object.keys(cfg.loai).find(k=>cfg.loai[k]===b.loai))
    info.append(art)
  }
  for(const v of d.xe_khac){
    readings.push([name,'',v.loai,pct(v.diem),'','','Chưa gắn biển'])
    info.insertAdjacentHTML('beforeend','<article><div class="row"><h3>'+esc(v.loai)+'</h3><b>'+pct(v.diem)+'</b></div><p>Chưa tìm thấy biển gắn với xe này.</p></article>')
  }
  if(bad.length)info.insertAdjacentHTML('beforeend','<details><summary>'+bad.length+' biển bị loại</summary>'+bad.map(b=>'<p>'+esc(b.ly_do)+' · '+pct(b.diem)+'</p>').join('')+'</details>')
}
$('download').onclick=()=>{
  const cell=v=>'"'+String(v).replace(/^[=+@\-\t\r]/,"'$&").replace(/^(\d\dE)(\d+)$/,'$1 $2').replaceAll('"','""')+'"'
  const csv=[['Ảnh','Biển số','Loại xe','Điểm loại xe','Điểm tìm biển','Điểm ký tự thấp nhất','Đánh giá'],...readings].map(r=>r.map(cell).join(',')).join('\r\n')
  const a=document.createElement('a')
  a.href=URL.createObjectURL(new Blob(['\ufeff',csv],{type:'text/csv'}))
  a.download='nhan_dien.csv';a.click()
  setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
function params(){
  return new URLSearchParams({nhom:group,tim:$('query').value,trang:page})
}
function route(key='doc'){
  if(!['so','cho','doc'].includes(key))key='doc'
  document.querySelectorAll('nav a').forEach(a=>a.classList.toggle('active',a.dataset.page===key))
  $('doc').hidden=key!=='doc'
  $('book').hidden=key==='doc'
  if(key==='doc'||!cfg)return
  group=key==='cho'?'cho':'trong'
  page=1
  $('query').value=''
  $('title').textContent=key==='cho'?'Cần duyệt':'Sổ xe vào ra'
  $('note').textContent=key==='cho'?'Kiểm tra biển số hoặc nhập số vé cho xe không có biển.':'Theo dõi phương tiện trong bãi và tra cứu lịch sử.'
  load()
}
document.querySelectorAll('nav a,.brand').forEach(a=>a.onclick=e=>{
  e.preventDefault()
  route(a.dataset.page || 'doc')
  window.scrollTo(0,0)
})
async function load(){
  const id=++request
  try{
    const d=await api('so?'+params())
    if(id!==request)return
    const review=group==='cho'
    badge(d.dem.cho)
    $('stats').innerHTML=[['Trong bãi','trong','book'],['Vào hôm nay','vao','arrow'],['Ra hôm nay','ra','out'],['Cần duyệt','cho','check']].map(([label,k,i])=>
      '<div class="stat"><small>'+label+'</small><b>'+d.dem[k]+'</b><i>'+icon(i)+'</i></div>').join('')
    $('tabs').hidden=$('csv').hidden=review
    document.querySelectorAll('[data-group]').forEach(b=>b.classList.toggle('active',b.dataset.group===group))
    const cols=review?['Biển số','Loại xe','Hướng','Thời gian','Lý do']:['Biển số','Loại xe','Giờ vào',...(group==='trong'?[]:['Giờ ra','Số phút','Ghi chú'])]
    $('head').innerHTML='<tr>'+cols.map(x=>'<th>'+x+'</th>').join('')+'<th></th></tr>'
    $('rows').replaceChildren()
    for(const r of d.dong){
      const tr=document.createElement('tr')
      const cells=[r.bien||'Chưa có',cfg.loai[r.loai]||r.loai||'—',...(review?[r.huong==='vao'?'Vào':'Ra',r.luc,r.ly_do||'Chưa chắc']:group==='trong'?[r.vao]:[r.vao||'—',r.ra||'—',r.phut??'—',r.ghi_chu])]
      tr.innerHTML=cells.map(v=>'<td>'+esc(v)+'</td>').join('')+'<td><button>'+(review?'Duyệt':'Chi tiết')+'</button></td>'
      tr.querySelector('button').onclick=()=>details(review?[r.ma]:[r.ma_vao,r.ma_ra].filter(Boolean))
      $('rows').append(tr)
    }
    $('empty').hidden=d.tong!==0
    $('empty').querySelector('h3').textContent=$('query').value?'Không có kết quả':review?'Đã duyệt hết lượt xe':group==='trong'?'Chưa có xe trong bãi':'Chưa có lượt xe'
    $('empty').querySelector('p').textContent=$('query').value?'Thử một phần khác của biển số.':review?'Các lượt chưa chắc sẽ xuất hiện tại đây.':'Lượt xe do camera hoặc người trực ghi sẽ xuất hiện tại đây.'
    $('amount').textContent=d.tong+' lượt'
    page=d.trang
    $('page').textContent=page+' / '+Math.max(1,Math.ceil(d.tong/20))
    $('prev').disabled=page<=1
    $('next').disabled=page*20>=d.tong
  }catch(e){notify(e.message)}
}
document.querySelectorAll('[data-group]').forEach(b=>b.onclick=()=>{group=b.dataset.group;page=1;load()})
$('query').oninput=()=>{page=1;load()}
$('prev').onclick=()=>{page--;load()}
$('next').onclick=()=>{page++;load()}
$('reload').onclick=load
$('csv').onclick=()=>{location.href='/api/csv?'+params()}
function input(v){
  return '<label>Biển số hoặc số vé<input name="bien" value="'+esc(v)+'" maxlength="32" placeholder="Ví dụ 51A-123.45" required autocomplete="off"></label>'
}
async function write(data,form){
  if(form.dataset.busy)return
  form.dataset.busy='1'
  try{
    await api('so',JSON.stringify(data))
    $('dialog').close()
    notify(data.lenh==='bo'?'Đã bỏ lượt ghi nhầm.':'Đã lưu vào sổ xe.')
    load()
  }catch(e){delete form.dataset.busy;notify(e.message)}
}
function manual(bien='',loai='Xe máy'){
  if(!cfg)return
  modal('Ghi lượt xe','<form>'+input(bien)+'<label>Loại xe<select name="loai">'+Object.entries(cfg.loai).filter(([k])=>k).map(([k,t])=>
    '<option value="'+esc(k)+'" '+(t===loai?'selected':'')+'>'+esc(t)+'</option>').join('')+
    '</select></label><label>Hướng<select name="huong"><option value="vao">Xe vào</option><option value="ra">Xe ra</option></select></label>'+
    '<button class="primary">Lưu vào sổ</button></form>')
  const form=$('body').querySelector('form')
  form.onsubmit=e=>{e.preventDefault();write({lenh:'them',...Object.fromEntries(new FormData(form))},form)}
  form.elements.bien.focus()
}
$('add').onclick=()=>manual()
async function details(ids){
  try{
    const rows=await Promise.all(ids.map(i=>api('luot?ma='+i)))
    modal('Chi tiết lượt xe',rows.map(r=>'<form><h3>'+(r.huong==='vao'?'Lúc vào':'Lúc ra')+' · '+esc(r.luc)+'</h3><p>'+esc(cfg.loai[r.loai]||r.loai)+' '+esc(!r.chac?r.ly_do:'')+'</p>'+
      ['anh','anh_bien'].filter(k=>r[k]).map(k=>'<img alt="Ảnh xe" src="/api/anh?ma='+r.ma+'&cot='+k+'">').join('')+
      input(r.bien)+'<div class="line"><button class="primary">'+(r.chac?'Lưu thay đổi':'Xác nhận')+'</button><button type="button" class="danger">Bỏ lượt này</button></div></form>').join(''))
    $('body').querySelectorAll('form').forEach((f,i)=>{
      const ma=rows[i].ma
      f.onsubmit=e=>{e.preventDefault();write({ma,lenh:'sua',bien:f.elements.bien.value},f)}
      f.querySelector('.danger').onclick=()=>{if(confirm('Bỏ lượt này khỏi sổ?'))write({ma,lenh:'bo'},f)}
    })
  }catch(e){notify(e.message)}
}
init().catch(e=>{$('connect').textContent='Mất kết nối';notify(e.message)})
