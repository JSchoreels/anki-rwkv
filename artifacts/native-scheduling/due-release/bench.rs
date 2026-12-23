use super::*;
use std::path::PathBuf;
use serde_json::json;
use std::time::Instant;
const N:usize=2000;
const STEPS:usize=40;
const DAY:i64=86400000;
const BASE:i64=1800000000000;
const TODAY:i64=200;
fn mix(i:usize,k:usize)->usize {
    let mut x=(i as u64+1)*1000003+(k as u64+1)*9176;
    x=(x^(x>>30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x=(x^(x>>27)).wrapping_mul(0x94d049bb133111eb);
    (x^(x>>31)) as usize
}
fn grade(i:usize,k:usize)->u8 {
    match mix(i,k)%100 {0..=14=>1,15..=24=>2,25..=92=>3,_=>4}
}
fn card(i:usize,show:i64,day:i64,last:Option<(i64,i64)>,answer:Option<(i64,u8)>)->ReviewInput{
    let id=10001+i as i64;
    let (elapsed,sec)=last.map_or((0,0),|(d,t)|(day-d,show/1000-t/1000));
    ReviewInput{card_id:id,note_id:Some(50000+id),deck_id:Some(200+(i%5) as i64),preset_id:Some(300+(i%5%2) as i64),
        is_query:answer.is_none(),ease:answer.map(|a|a.1),duration_millis:answer.map(|a|a.0),
        card_type:Some(if last.is_some(){2}else{0}),day_offset:Some(day),
        current_elapsed_days:Some(elapsed),current_elapsed_seconds:Some(sec),
        target_retentions:if answer.is_none(){[Some(0.82);4]}else{[None;4]},
        enforce_grade_order:false,show_millis:Some(show)}
}
fn fixture()->(Vec<ReviewInput>,Vec<Option<(i64,i64)>>){
    let mut events=vec![];
    for i in 0..N {
        let n=3+mix(i,1)%8;
        let mut day=TODAY-1-(mix(i,2)%36) as i64;
        for j in (0..n).rev() {
            events.push((day,mix(i,3+j),i,j));
            day-=1+(mix(i,23+j)%(2+2*j)) as i64;
        }
    }
    events.sort_unstable();
    let mut last=vec![None;N];
    let mut h=vec![];
    let mut clock=0i64;
    for (day,_,i,j) in events {
        assert!(day>0);
        let show=clock.max(BASE+(day-TODAY)*DAY)+500+(mix(i,42+j)%4500) as i64;
        let duration=1400+(mix(i,64+j)%12000) as i64;
        h.push(card(i,show,day,last[i],Some((duration,grade(i,84+j)))));
        clock=show+duration;
        last[i]=Some((day,clock));
    }
    assert!(clock<BASE-100000);
    (h,last)
}
fn asset(key:&str)->PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../qt/aqt/rwkv_inference").join(key).join("weights.f32.bin")
}
fn alone(key:&str)->RwkvRuntime {
    RwkvRuntime::load_with_precision(asset(key),0.82,36500,StatePrecision::parse("compact_lowrank").unwrap(),ModelKind::parse(key).unwrap()).unwrap()
}
fn pair(a:&str,b:&str)->RwkvRuntime {
    RwkvRuntime::load_paired(asset(a),asset(b),0.82,36500,StatePrecision::parse("compact_lowrank").unwrap(),ModelKind::parse(a).unwrap(),ModelKind::parse(b).unwrap()).unwrap()
}
fn make(k:usize)->RwkvRuntime {match k {0=>pair("sm118","sm113"),1=>pair("sm195th","sm205sio"),_=>alone("sm113")}}
fn memory(rt:&RwkvRuntime)->usize {
    let v=rt.warm_up_snapshot().unwrap();
    let mut total=rt.cache_state().len()+v.global_state.map_or(0,|x|x.len());
    for list in [v.card_states,v.deck_states,v.note_states,v.preset_states] {for (_,b) in list{total+=b.len();}}
    total
}
fn score(rt:&mut RwkvRuntime,pool:&[usize],clock:i64,last:&[Option<(i64,i64)>])->Vec<f32>{
    let s=rt.predict_retrievability_many_from_warm_up(pool.iter().map(|&i|card(i,clock,TODAY,last[i],None)).collect()).unwrap();
    assert!(s.len()==pool.len() && s.iter().all(|x|x.is_finite() && *x>=0. && *x<=1.));
    s
}
// Due cards at 82%, lowest recall first, card number as tie break.
fn queue(pool:&[usize],s:&[f32])->Vec<usize>{
    let mut q:Vec<usize>=(0..pool.len()).filter(|&i|s[i]<=0.82).collect();
    q.sort_by(|&a,&b|s[a].partial_cmp(&s[b]).unwrap().then(pool[a].cmp(&pool[b])));
    q.into_iter().map(|i|pool[i]).collect()
}
fn ns(t:Instant)->u64 {t.elapsed().as_nanos() as u64}
fn bits(s:&[f32])->Vec<u32>{s.iter().map(|x|x.to_bits()).collect()}
#[test]
#[ignore]
fn due_release(){
    assert!(SMALL_MODEL && !cfg!(debug_assertions));
    let (h,mut last)=fixture();
    let mut rts:Vec<RwkvRuntime>=(0..3).map(make).collect();
    // Replay is timed twice per setup, in opposite orders, on fresh runtimes.
    let mut replay=vec![vec![];3];
    for order in [[0usize,1,2],[2,1,0]] {
        for k in order {
            let mut rt=make(k);
            let t=Instant::now();
            rt.warm_up_reviews(h.clone(),false).unwrap();
            replay[k].push(ns(t));
            rts[k]=rt;
        }
    }
    let bytes:Vec<usize>=rts.iter().map(memory).collect();
    eprintln!("replayed {} reviews",h.len());
    let mut pool:Vec<usize>=(0..N).collect();
    let mut clock=BASE;
    let mut rows=vec![];
    for step in 0..STEPS {
        let mut refresh=[0u64;3];
        let mut scores=vec![vec![];3];
        for j in 0..3 {
            let k=(step+j)%3;
            let t=Instant::now();
            scores[k]=score(&mut rts[k],&pool,clock,&last);
            refresh[k]=ns(t);
        }
        let queues:Vec<Vec<usize>>=scores.iter().map(|s|queue(&pool,s)).collect();
        // SM113 inside today's pair and SM113 alone must agree exactly.
        assert_eq!(bits(&scores[0]),bits(&scores[2]));
        let mut idle=vec![];
        if step%10==0 {
            for sec in [5i64,60,600] {
                for k in 0..2 {
                    let s=score(&mut rts[k],&pool,clock+sec*1000,&last);
                    let q=queue(&pool,&s);
                    let (mut a,mut b)=(queues[k].clone(),q.clone());
                    a.sort_unstable();b.sort_unstable();
                    idle.push(json!({"setup":k,"seconds":sec,"before":a.len(),"after":b.len(),"same_set":a==b,"same_order":queues[k]==q,"same_first":queues[k].first()==q.first()}));
                }
            }
        }
        let chosen=*queues[2].first().unwrap_or(&pool[0]);
        let t=Instant::now();
        score(&mut rts[1],&[chosen],clock,&last);
        let one=ns(t);
        let show=clock+400+(mix(step,151)%3000) as i64;
        let duration=1400+(mix(step,152)%9400) as i64;
        let answer=card(chosen,show,TODAY,last[chosen],Some((duration,grade(chosen,142))));
        let mut saved=json!(null);
        if step%10==0 {
            // Save, restore into a fresh runtime, then answer and undo, for the queue model and the live pair.
            let mut out=vec![];
            for k in 0..3 {
                let t=Instant::now();
                let cache=rts[k].cache_state();
                let snap=rts[k].warm_up_snapshot().unwrap();
                let save=ns(t);
                let mut fresh=make(k);
                let t=Instant::now();
                fresh.restore_cache_state(&cache).unwrap();
                fresh.restore_warm_up_snapshot(snap).unwrap();
                let load=ns(t);
                assert_eq!(bits(&scores[k]),bits(&score(&mut fresh,&pool,clock,&last)),"restore {k}");
                let cache=fresh.cache_state();
                let snap=fresh.warm_up_snapshot().unwrap();
                fresh.warm_up_reviews(vec![answer.clone()],false).unwrap();
                assert_ne!(bits(&scores[k]),bits(&score(&mut fresh,&pool,clock,&last)),"answer has no effect {k}");
                fresh.restore_cache_state(&cache).unwrap();
                fresh.restore_warm_up_snapshot(snap).unwrap();
                assert_eq!(bits(&scores[k]),bits(&score(&mut fresh,&pool,clock,&last)),"undo {k}");
                out.push(json!({"save_ns":save,"load_ns":load}));
            }
            saved=json!(out);
        }
        let mut update=[0u64;3];
        for j in 0..3 {
            let k=(step+j)%3;
            let t=Instant::now();
            rts[k].warm_up_reviews(vec![answer.clone()],false).unwrap();
            update[k]=ns(t);
        }
        rows.push(json!({"cards":pool.len(),"due":queues.iter().map(Vec::len).collect::<Vec<_>>(),"refresh_ns":refresh,"one_card_ns":one,"update_ns":update,"idle":idle,"saved":saved}));
        clock=show+duration;
        last[chosen]=Some((TODAY,clock));
        pool.retain(|&i|i!=chosen);
    }
    let f=std::fs::OpenOptions::new().create_new(true).write(true).open(std::env::var("FACTORY_OUTPUT").unwrap()).unwrap();
    serde_json::to_writer(f,&json!({"reviews":h.len(),"cards":N,"setups":["today","new","queue model alone"],"replay_ns":replay,"bytes":bytes,"rows":rows})).unwrap();
}
