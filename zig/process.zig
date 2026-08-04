//! Native child-process watching through `uv_process_t`.
//!
//! Python prepares argv, env and stdio descriptors; libuv owns process
//! lifecycle and delivers exit status on the loop thread.  A capsule is the
//! deliberately tiny Python-facing handle: the asyncio subprocess transport
//! owns it, and a native reference keeps it alive until `uv_close` completes.

const std = @import("std");
const py = @import("py.zig");
const c = py.c;
const uv = @import("uv.zig");
const loopmod = @import("loop.zig");

const alloc = std.heap.c_allocator;
const capsule_name: [*:0]const u8 = "zuv.ProcessHandle";

const ProcessData = struct {
    memory: []align(16) u8,
    loop: ?*py.Object,
    callback: ?*py.Object,
    capsule: ?*py.Object,
    exited: bool = false,
    closing: bool = false,

    fn process(self: *ProcessData) *uv.Process {
        return @ptrCast(self.memory.ptr);
    }
};

fn fromCapsule(obj: *py.Object) py.Error!*ProcessData {
    const ptr = c.PyCapsule_GetPointer(obj, capsule_name) orelse return py.Error.Python;
    return @ptrCast(@alignCast(ptr));
}

fn capsuleDestructor(obj: ?*py.Object) callconv(.c) void {
    const ptr = c.PyCapsule_GetPointer(obj, capsule_name) orelse {
        c.PyErr_Clear();
        return;
    };
    const self: *ProcessData = @ptrCast(@alignCast(ptr));
    py.clear(&self.callback);
    py.clear(&self.loop);
    alloc.free(self.memory);
    alloc.destroy(self);
}

fn onClosed(handle_: ?*uv.Handle) callconv(.c) void {
    const process: *uv.Process = @ptrCast(@alignCast(handle_ orelse return));
    const self: *ProcessData = @ptrCast(@alignCast(uv.getData(process).?));
    const st = loopmod.asLoop(self.loop.?).state();
    st.gilEnter();
    py.clear(&self.callback);
    py.clear(&self.loop);
    const capsule = self.capsule.?;
    self.capsule = null;
    py.decref(capsule);
    st.gilExit();
}

fn beginClose(self: *ProcessData) void {
    if (self.closing) return;
    self.closing = true;
    uv.uv_close(uv.asHandle(self.process()), onClosed);
}

fn onExit(process_: ?*uv.Process, exit_status: i64, term_signal: c_int) callconv(.c) void {
    const process = process_ orelse return;
    const self: *ProcessData = @ptrCast(@alignCast(uv.getData(process).?));
    const st = loopmod.asLoop(self.loop.?).state();
    st.gilEnter();
    defer st.gilExit();

    self.exited = true;
    const returncode: i64 = if (term_signal != 0) -@as(i64, term_signal) else exit_status;
    if (!st.closed) {
        const value = py.int(returncode);
        if (value) |arg| {
            defer py.decref(arg);
            const result = c.PyObject_CallOneArg(self.callback.?, arg);
            if (result) |r| {
                py.decref(r);
            } else {
                const exc = c.PyErr_GetRaisedException();
                if (exc) |e| {
                    defer py.decref(e);
                    loopmod.callExceptionHandler(loopmod.asLoop(self.loop.?), "Error in process exit callback", e, null);
                }
            }
        } else {
            c.PyErr_Clear();
        }
    }
    beginClose(self);
}

fn bytesZ(obj: *py.Object) py.Error![*:0]const u8 {
    if (c.PyBytes_Check(obj) == 0) return py.errType("process arguments must be bytes");
    return @ptrCast(c.PyBytes_AsString(obj) orelse return py.Error.Python);
}

fn tupleStrings(obj: *py.Object) py.Error![]?[*:0]const u8 {
    const count = c.PyTuple_Size(obj);
    if (count < 0) return py.Error.Python;
    const values = alloc.alloc(?[*:0]const u8, @as(usize, @intCast(count)) + 1) catch return py.errNoMemory();
    errdefer alloc.free(values);
    for (0..@intCast(count)) |i| {
        const item = c.PyTuple_GetItem(obj, @intCast(i)) orelse return py.Error.Python;
        values[i] = try bytesZ(item);
    }
    values[@intCast(count)] = null;
    return values;
}

/// `loop._spawn_process(callback, file, argv, env, cwd, flags, stdio)`.
pub fn spawn(self_obj: *py.Object, args: []const ?*py.Object) py.Error!*py.Object {
    try py.expectArgs(args, 7, "_spawn_process");
    const loop = loopmod.asLoop(self_obj);
    const st = loop.state();
    if (st.closed) return py.errRuntime("Event loop is closed");

    const file = try bytesZ(args[1].?);
    const argv = try tupleStrings(args[2].?);
    defer alloc.free(argv);

    var env: ?[]?[*:0]const u8 = null;
    if (!py.isNone(args[3].?)) env = try tupleStrings(args[3].?);
    defer if (env) |values| alloc.free(values);

    const cwd: ?[*:0]const u8 = if (py.isNone(args[4].?)) null else try bytesZ(args[4].?);
    const flags: c_uint = @intCast(try py.asCInt(args[5].?));

    if (c.PyTuple_Size(args[6].?) != 3) return py.errValue("stdio must contain stdin, stdout and stderr");
    var stdio: [3]uv.StdioContainer = undefined;
    for (&stdio, 0..) |*entry, i| {
        const item = c.PyTuple_GetItem(args[6].?, @intCast(i)) orelse return py.Error.Python;
        entry.* = .{
            .flags = uv.StdioFlags.inherit_fd,
            .data = .{ .fd = try py.asCInt(item) },
        };
    }

    var capsule_owns_data = false;
    const memory = alloc.alignedAlloc(u8, .@"16", uv.uv_handle_size(.process)) catch return py.errNoMemory();
    errdefer if (!capsule_owns_data) alloc.free(memory);
    const self = alloc.create(ProcessData) catch return py.errNoMemory();
    errdefer if (!capsule_owns_data) alloc.destroy(self);
    self.* = .{ .memory = memory, .loop = py.newref(self_obj), .callback = py.newref(args[0].?), .capsule = null };
    errdefer if (!capsule_owns_data) {
        py.clear(&self.callback);
        py.clear(&self.loop);
    };

    const capsule = c.PyCapsule_New(self, capsule_name, capsuleDestructor) orelse return py.Error.Python;
    self.capsule = capsule;
    capsule_owns_data = true;
    uv.setData(self.process(), self);

    const options = uv.ProcessOptions{
        .exit_cb = onExit,
        .file = file,
        .args = argv.ptr,
        .env = if (env) |values| values.ptr else null,
        .cwd = cwd,
        .flags = flags,
        .stdio_count = 3,
        .stdio = &stdio,
        .uid = 0,
        .gid = 0,
    };
    const status = uv.uv_spawn(st.uvloop, self.process(), &options);
    if (status < 0) {
        // `uv_spawn` initializes the handle even when exec fails.  Keep the
        // capsule's sole reference as native ownership until `uv_close` has
        // removed the handle from the loop and its callback can free storage.
        beginClose(self);
        return py.errUv(status);
    }

    // The libuv handle owns one reference until its close callback.  The
    // returned reference belongs to the Python subprocess transport.
    py.incref(capsule);
    return capsule;
}

pub fn pid(_: *py.Object, capsule: *py.Object) py.Error!*py.Object {
    return py.int(uv.uv_process_get_pid((try fromCapsule(capsule)).process())) orelse py.Error.Python;
}

pub fn kill(_: *py.Object, args: []const ?*py.Object) py.Error!*py.Object {
    try py.expectArgs(args, 2, "_process_kill");
    const self = try fromCapsule(args[0].?);
    if (self.exited or self.closing) {
        c.PyErr_SetNone(@ptrCast(c.PyExc_ProcessLookupError));
        return py.Error.Python;
    }
    try py.errUvIfNeg(uv.uv_process_kill(self.process(), try py.asCInt(args[1].?)));
    return py.noneRef();
}

/// Loop shutdown must reap, not merely detach, a live child.
pub fn closeFromLoop(handle: *uv.Handle) void {
    const self: *ProcessData = @ptrCast(@alignCast(uv.getData(handle).?));
    if (!self.exited) _ = uv.uv_process_kill(self.process(), @intCast(@intFromEnum(std.posix.SIG.KILL)));
    if (self.exited) beginClose(self);
}
