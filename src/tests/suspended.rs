//! Tests for the xdg-toplevel suspended state on windows that cannot be visible.
//!
//! Windows that stay invisible for a few seconds (monitors powered off, minimized) are told that
//! they are suspended, and must be un-suspended as soon as they are visible again.

use std::thread;
use std::time::Duration;

use smithay::backend::renderer::element::{
    Id, RenderElementPresentationState, RenderElementState, RenderElementStates,
};
use smithay::reexports::wayland_protocols::xdg::shell::client::xdg_toplevel;
use wayland_client::protocol::wl_surface::WlSurface;

use super::client::ClientId;
use super::*;

fn power_off_monitors(f: &mut Fixture) {
    let crate::niri::State { backend, niri, .. } = f.niri_state();
    niri.deactivate_monitors(backend);
}

fn power_on_monitors(f: &mut Fixture) {
    let crate::niri::State { backend, niri, .. } = f.niri_state();
    niri.activate_monitors(backend);
}

fn map_window(f: &mut Fixture, id: ClientId) -> WlSurface {
    let window = f.client(id).create_window();
    let surface = window.surface.clone();
    window.commit();
    f.roundtrip(id);
    let window = f.client(id).window(&surface);
    window.attach_new_buffer();
    window.ack_last_and_commit();
    f.double_roundtrip(id);
    surface
}

/// Pretends that a frame with all windows of the output was shown.
///
/// The headless backend doesn't render, so on its own it never reports any surface as visible.
fn present_frame(f: &mut Fixture, id: ClientId) {
    let output = f.niri_output(1);
    let niri = f.niri();
    let mut states = RenderElementStates::default();
    for mapped in niri.layout.windows_for_output(&output) {
        mapped.window.with_surfaces(|surface, _| {
            states.states.insert(
                Id::from_wayland_resource(surface),
                RenderElementState {
                    visible_area: 1,
                    presentation_state: RenderElementPresentationState::Rendering { reason: None },
                    needs_capture: false,
                },
            );
        });
    }
    niri.update_primary_scanout_output(&output, &states);
    f.double_roundtrip(id);
}

/// Waits out the delay before an invisible window becomes suspended.
fn wait_for_suspend(f: &mut Fixture, id: ClientId) {
    f.double_roundtrip(id);
    thread::sleep(Duration::from_millis(3100));
    f.double_roundtrip(id);
}

/// Whether the last configure that the window received had the suspended state.
fn last_suspended(f: &mut Fixture, id: ClientId, surface: &WlSurface) -> bool {
    let window = f.client(id).window(surface);
    let (_, configure) = window.configures_received.last().unwrap();
    configure.states.contains(&xdg_toplevel::State::Suspended)
}

#[test]
fn suspended_on_power_off_and_cleared_on_power_on() {
    let mut f = Fixture::new();
    f.add_output(1, (1920, 1080));
    let id = f.add_client();
    let surface = map_window(&mut f, id);
    present_frame(&mut f, id);

    wait_for_suspend(&mut f, id);
    assert!(!last_suspended(&mut f, id, &surface));

    power_off_monitors(&mut f);
    wait_for_suspend(&mut f, id);
    assert!(last_suspended(&mut f, id, &surface));

    power_on_monitors(&mut f);
    present_frame(&mut f, id);
    assert!(!last_suspended(&mut f, id, &surface));
}

#[test]
fn window_opened_while_monitors_off_is_unsuspended_on_power_on() {
    let mut f = Fixture::new();
    f.add_output(1, (1920, 1080));
    power_off_monitors(&mut f);

    let id = f.add_client();
    let surface = map_window(&mut f, id);
    wait_for_suspend(&mut f, id);
    assert!(last_suspended(&mut f, id, &surface));

    power_on_monitors(&mut f);
    present_frame(&mut f, id);
    assert!(!last_suspended(&mut f, id, &surface));
}

#[test]
fn suspended_while_minimized() {
    let mut f = Fixture::new();
    f.add_output(1, (1920, 1080));
    let id = f.add_client();
    let surface = map_window(&mut f, id);
    present_frame(&mut f, id);

    let window = f.niri().layout.windows().next().unwrap().1.window.clone();
    f.niri().layout.minimize_window(&window);
    wait_for_suspend(&mut f, id);
    assert!(last_suspended(&mut f, id, &surface));

    f.niri().layout.unminimize_window(&window);
    present_frame(&mut f, id);
    assert!(!last_suspended(&mut f, id, &surface));
}
