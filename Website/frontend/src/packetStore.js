/** Drafts and serialized saves outlive route components. */
export function createPacketStore(save, delay = 600) {
  let snapshot = {draft:null, status:'Saved on this computer'};
  let generation = 0, pending = null, timer = null, chain = Promise.resolve();
  const listeners = new Set();
  const publish = update => { snapshot = {...snapshot,...update}; listeners.forEach(listener=>listener()); };
  function flush() {
    clearTimeout(timer);
    if (pending) {
      const batch = pending;
      pending = null;
      chain = chain.catch(()=>{}).then(()=>save(batch.payload)).then(()=>{
        if (batch.generation === generation) publish({status:'Saved on this computer'});
      }).catch(error=>{
        if (batch.generation === generation) {
          pending = batch;
          publish({status:'Could not save. Edit or export to retry.'});
        }
        throw error;
      });
    }
    return chain;
  }
  return {
    getSnapshot:()=>snapshot,
    subscribe:listener=>{listeners.add(listener);return()=>listeners.delete(listener);},
    initialize:workspace=>{if(snapshot.draft===null)publish({draft:{title:workspace.title,notes:workspace.notes||''}});},
    edit:payload=>{
      generation += 1;
      pending = {payload:{...payload},generation};
      publish({draft:{...payload},status:'Saving…'});
      clearTimeout(timer);
      timer = setTimeout(()=>flush().catch(()=>{}),delay);
    },
    flush,
  };
}
