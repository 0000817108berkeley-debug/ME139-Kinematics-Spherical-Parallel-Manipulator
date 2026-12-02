// Run with node dashboard/tests/test_renderer.cjs.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

async function testRenderer() {
    const frames = [];
    const calls = [];
    let release;
    const graph = {data: [{}], layout: {scene: {camera: {eye: {x: 2}}}}};
    const Plotly = {
        restyle: (target, update) => {
            calls.push(update.x[0][0]);
            return new Promise(resolve => { release = resolve; });
        },
        react: async (target, data, layout) => {
            target.data = data;
            target.layout = layout;
        }
    };
    const context = {
        window: {dash_clientside: {no_update: {}}, Plotly}, Plotly,
        document: {querySelector: () => graph},
        requestAnimationFrame: callback => frames.push(callback),
        setTimeout, clearTimeout, performance, console
    };
    vm.runInNewContext(fs.readFileSync(path.join(
        __dirname, '../assets/kinematics.js'), 'utf8'), context);
    const render = context.window.dash_clientside.kinematics.render_fk;
    const pose = value => ({traces: [{x: [value], y: [0], z: [0]}]});
    render(pose(1));
    const first = frames.shift()();
    render(pose(2));
    render(pose(3));
    assert.deepEqual(calls, [1]);
    assert.equal(frames.length, 0, 'renders must not overlap');
    release();
    await first;
    const last = frames.shift()();
    assert.deepEqual(calls, [1, 3], 'intermediate pose must be discarded');
    release();
    await last;
    assert.equal(frames.length, 0, 'final pose must drain without more input');

    render({empty: true, status: 'Unreachable'});
    await frames.shift()();
    assert.equal(graph.data.length, 0);
    assert.equal(graph.layout.annotations[0].text, 'Unreachable');
    render(pose(4));
    await frames.shift()();
    assert.equal(graph.data[0].type, 'scatter3d');
    assert.equal(graph.data[0].x[0], 4);
    assert.equal(graph.layout.annotations.length, 0);
    assert.equal(graph.layout.scene.camera.eye.x, 2);
    render({traces: [pose(5).traces[0], pose(6).traces[0]]});
    await frames.shift()();
    assert.equal(graph.data.length, 2, 'frame toggle must rebuild trace structure');
    console.log('Renderer queue, final pose, invalid recovery, camera and toggle checks passed');
}
async function testInteractions() {
    const frames = [], calls = [], timers = new Map(), docEvents = {}, winEvents = {};
    let clock = 0, timerId = 0, q = 1;
    const ids = ['fk-plot', 'ik-plot', 'intermediate-plot', 'workspace-plot'];
    const graphs = Object.fromEntries(ids.map(id => {
        const listeners = {};
        return [id, {id, offsetParent: {}, data: Array.from({length: id.includes('space') || id.includes('intermediate') ? 4 : 1}, () => ({})),
            layout: {scene: {camera: {eye: {x: 2, y: 2, z: 1}}}},
            on: (name, fn) => { (listeners[name] ||= new Set()).add(fn); },
            removeListener: (name, fn) => listeners[name].delete(fn),
            emit: (name, data) => { for (const fn of listeners[name] || []) fn(data); },
            listenerCount: name => (listeners[name] || new Set()).size}];
    }));
    const trace = value => ({x: [value], y: [0], z: [0]});
    const Plotly = {
        restyle: async (graph, update) => calls.push({id: graph.id, kind: 'restyle', x: update.x[0][0], camera: JSON.parse(JSON.stringify(graph.layout.scene.camera))}),
        react: async (graph, data, layout) => {
            calls.push({id: graph.id, kind: 'react'}); graph.data = data; graph.layout = layout;
        }
    };
    const dash = {no_update: {}, set_props: () => {}, callback_context: {}};
    const context = {window: {dash_clientside: dash, Plotly,
        addEventListener: (name, fn) => { winEvents[name] = fn; }}, Plotly, console, AbortController,
        document: {querySelector: selector => graphs[selector.split(' ')[0].slice(1)],
            addEventListener: (name, fn) => { docEvents[name] = fn; }},
        performance: {now: () => clock}, requestAnimationFrame: fn => frames.push(fn),
        setTimeout: (fn, delay) => { timers.set(++timerId, {fn, due: clock + delay}); return timerId; },
        clearTimeout: id => timers.delete(id),
        fetch: async (url, options) => ({ok: true, json: async () => ({sequence: JSON.parse(options.body).sequence,
            pose: {angles_deg: [q,q,q], euler_deg: [q,q,q], passive_deg: [q,q,q]}, traces: [trace(q)]})})};
    vm.runInNewContext(fs.readFileSync(path.join(__dirname, '../assets/kinematics.js'), 'utf8'), context);
    const api = context.window.dash_clientside.kinematics;
    async function advance(ms=0) {
        clock += ms;
        for (const [id, task] of [...timers]) {
            if (task.due <= clock && timers.has(id)) { timers.delete(id); await task.fn(); }
        }
        while (frames.length) await frames.shift()();
    }
    const config = {intermediate_ranges: [[-30,30],[-30,30],[-30,30]], workspace_ranges: [[-30,30],[-30,30],[-30,30]]};
    async function pose(value) {
        q = value; dash.callback_context.triggered_id = 'theta1';
        api.control_fk(value,value,value,0,['on'],config);
        api.render_ik({traces: [trace(value)]});
        await advance();
    }
    const event = (id, pointerId=1) => ({pointerId, target: {closest: () => graphs[id]}});
    await pose(1);
    for (const id of ids) {
        await advance(200);
        docEvents.pointerdown(event(id));
        graphs[id].emit('plotly_relayouting', {'scene.camera': {eye: {x: 4, y: 3, z: 2}}});
        graphs[id].emit('plotly_relayouting', {'scene.camera.eye.x': 5});
        const start = calls.length;
        await pose(++q);
        assert.ok(calls.slice(start).some(call => call.id === id && call.kind === 'restyle'), `${id} keeps animating during drag`);
        assert.equal(calls.filter(call => call.id === id).at(-1).camera.eye.x, 5, 'moving camera survives coordinate update');
        const afterFirst = calls.length;
        await pose(++q); await pose(++q);
        assert.equal(calls.slice(afterFirst).filter(call => call.id === id).length, 0, 'active camera has bounded draw rate');
        assert.ok(calls.slice(afterFirst).some(call => call.id !== id), 'other plots remain responsive');
        await advance(100);
        assert.equal(calls.filter(call => call.id === id).at(-1).x, id.includes('plot') && (id === 'workspace-plot' || id === 'intermediate-plot') ? -30 : q);
        winEvents.pointerup({pointerId: 1}); // release outside the canvas
        await advance();
        assert.equal(graphs[id].listenerCount('plotly_relayouting'), 1, 'one camera listener per graph');
    }
    // Only scene reconstruction waits for release; keep the latest structure.
    docEvents.pointerdown(event('fk-plot',2));
    api.render_fk({traces: [trace(8),trace(9)]});
    await advance(100);
    assert.equal(graphs['fk-plot'].data.length, 1);
    graphs['fk-plot'].emit('plotly_relayouting', {'scene.camera.eye.x': 7});
    winEvents.pointercancel({pointerId:2}); await advance();
    assert.equal(graphs['fk-plot'].data.length, 2);
    assert.equal(graphs['fk-plot'].layout.scene.camera.eye.x, 7);
    // Wheel zoom allows animation and flushes pending structural work on idle.
    docEvents.wheel(event('workspace-plot'));
    graphs['workspace-plot'].emit('plotly_relayout', {'scene.camera.eye.z': 4});
    api.render_workspace({full_figure: {data: graphs['workspace-plot'].data, layout: {scene: {camera: {eye: {x: 99}}}}}});
    await pose(++q); await advance(100);
    assert.equal(calls.filter(call => call.id === 'workspace-plot').at(-1).kind, 'restyle');
    await advance(60);
    assert.equal(graphs['workspace-plot'].layout.scene.camera.eye.z, 4);
    assert.equal(graphs['workspace-plot'].layout.scene.camera.eye.x, 5);
    docEvents.pointerdown(event('ik-plot',3));
    api.render_ik({empty: true, status: 'Unreachable'});
    winEvents.blur(); await advance();
    assert.equal(graphs['ik-plot'].data.length, 0);
    assert.equal(timers.size, 0, 'finished interactions leave no wake timers');
    console.log('All four plots animate during orbit/zoom; camera, throttling, structural deferral and release checks passed');
}
module.exports = testRenderer().then(testInteractions);
if (require.main === module) {
    module.exports.catch(error => { console.error(error); process.exitCode = 1; });
}
