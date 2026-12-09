import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createPacketStore} from './src/packetStore.js';

test('draft survives subscriber removal and remount while a save is in flight', async()=>{
  let resolve;
  const store=createPacketStore(()=>new Promise(done=>{resolve=done;}),60000);
  store.initialize({title:'Initial',notes:'Old notes'});
  const unsubscribe=store.subscribe(()=>{});
  store.edit({title:'Changed',notes:'New notes'});
  const saved=store.flush();
  await Promise.resolve(); await Promise.resolve();
  unsubscribe();
  // Route remounts must not initialize the new draft from stale App workspace.
  store.initialize({title:'Initial',notes:'Old notes'});
  assert.deepEqual(store.getSnapshot().draft,{title:'Changed',notes:'New notes'});
  resolve(); await saved;
  assert.equal(store.getSnapshot().status,'Saved on this computer');
});

test('an older response cannot report a newer draft as saved; writes remain ordered',async()=>{
  const calls=[],resolvers=[];
  const store=createPacketStore(payload=>{calls.push(payload);return new Promise(resolve=>resolvers.push(resolve));},60000);
  store.initialize({title:'Test',notes:''});
  store.edit({title:'Test',notes:'First'});
  const first=store.flush();
  await Promise.resolve(); await Promise.resolve();
  store.edit({title:'Test',notes:'Second'});
  const second=store.flush();
  assert.equal(calls.length,1);
  resolvers[0]();await first;
  assert.equal(store.getSnapshot().status,'Saving…');
  await Promise.resolve();await Promise.resolve();
  assert.equal(calls.length,2);
  resolvers[1]();await second;
  assert.deepEqual(calls.map(p=>p.notes),['First','Second']);
  assert.equal(store.getSnapshot().draft.notes,'Second');
  assert.equal(store.getSnapshot().status,'Saved on this computer');
});

test('failed latest draft remains available and can be retried without losing text',async()=>{
  let fail=true;
  const store=createPacketStore(async()=>{if(fail)throw new Error('offline');},60000);
  store.edit({title:'Retain me',notes:'Unsaved text'});
  await assert.rejects(store.flush(),/offline/);
  assert.equal(store.getSnapshot().draft.notes,'Unsaved text');
  assert.match(store.getSnapshot().status,/Could not save/);
  fail=false;await store.flush();
  assert.equal(store.getSnapshot().status,'Saved on this computer');
});
