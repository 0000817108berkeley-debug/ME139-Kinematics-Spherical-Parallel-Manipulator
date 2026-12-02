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
        setTimeout, console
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
module.exports = testRenderer();
if (require.main === module) {
    module.exports.catch(error => { console.error(error); process.exitCode = 1; });
}
