const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

async function testController() {
    const timers = new Map(), requests = [], props = {};
    let nextTimer = 0, clock = 0;
    const dash = {no_update: {}, callback_context: {},
        set_props: (id, value) => { props[id] = value; }};
    const context = {
        window: {dash_clientside: dash},
        performance: {now: () => clock}, AbortController, console,
        requestAnimationFrame: () => {},
        setTimeout: (fn, delay) => { timers.set(++nextTimer, {fn, delay}); return nextTimer; },
        clearTimeout: id => timers.delete(id),
        fetch: (url, options) => new Promise(resolve => requests.push({
            body: JSON.parse(options.body), resolve
        }))
    };
    vm.runInNewContext(fs.readFileSync(path.join(__dirname, '../assets/kinematics.js'), 'utf8'), context);
    const control = context.window.dash_clientside.kinematics.control_fk;
    const config = {period: 18, ramp: 2.4, center: [15,15,15], amplitudes: [9,11,8],
        phases: [0,Math.PI/2,Math.PI], interval_ms: 40};
    function input(trigger, q, clicks=0) {
        dash.callback_context.triggered_id = trigger;
        control(...q, clicks, ['on'], config);
    }
    function runTimer() {
        const entry = [...timers].find(([, t]) => t.delay < 8000);
        assert.ok(entry, 'controller must schedule pending work');
        timers.delete(entry[0]);
        return entry[1].fn();
    }
    function finish(request) {
        const q = request.body.angles;
        request.resolve({ok: true, json: async () => ({sequence: request.body.sequence,
            pose: {angles_deg: q, passive_deg: [1,2,3], euler_deg: [4,5,6]},
            angles_text: q.join(','), status: 'Verified', orientation: '4,5,6', matrix: 'matrix',
            jacobian: 'forward Jacobian', inverse_jacobian: 'inverse angular Jacobian',
            jacobian_status: 'condition number 2', traces: []})});
    }
    input(undefined, [0,0,0]);
    const first = runTimer();
    input('theta1', [10,0,0]);
    input('theta1', [20,0,0]);
    await runTimer();
    assert.equal(requests.length, 1, 'only one request may be in flight');
    finish(requests[0]); await first;
    assert.equal(props['fk-pose'], undefined, 'stale response must not replace latest input');
    const latest = runTimer();
    assert.deepEqual(requests[1].body.angles, [20,0,0]);
    finish(requests[1]); await latest;
    assert.equal(props['fk-pose'].data.angles_deg[0], 20);
    assert.equal(props['fk-orientation'].children, '4,5,6');
    assert.equal(props['fk-matrix'].children, 'matrix');
    assert.equal(props['fk-jacobian'].children, 'forward Jacobian');
    assert.equal(props['fk-inverse-jacobian'].children, 'inverse angular Jacobian');
    assert.equal(props['fk-jacobian-status'].children, 'condition number 2');

    input('fk-animation-button', [20,0,0], 1);
    const play = runTimer();
    finish(requests[2]); await play;
    assert.equal(props['fk-animation-button'].children, 'Pause FK');
    // Echoes from programmatic slider updates must not pause the animation.
    input('theta1', props['fk-pose'].data.angles_deg, 1);
    assert.equal(props['fk-animation-button'].children, 'Pause FK');
    clock = 4000;
    const next = runTimer();
    assert.notDeepEqual(requests[3].body.angles, [20,0,0]);
    input('fk-animation-button', [20,0,0], 2);
    finish(requests[3]); await next;
    const paused = runTimer();
    finish(requests[4]); await paused;
    assert.equal(props['fk-animation-button'].children, 'Animate FK');
    assert.equal(timers.size, 0, 'pause must leave no animation or retry timers');
    assert.equal(props['fk-pose'].data.angles_deg[0], 20);
}
module.exports = testController();
if (require.main === module) module.exports.then(() => console.log('Controller checks passed')).catch(e => {
    console.error(e); process.exitCode = 1;
});
