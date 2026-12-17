use eframe::egui;

const SIZE: usize = 32;

/// Generate a crisp 32x32 RGBA shield icon (emerald when active, amber with slash when paused).
pub fn generate_shield_rgba(paused: bool) -> Vec<u8> {
    let mut rgba = vec![0u8; SIZE * SIZE * 4];
    let accent = if paused {
        [245u8, 158, 11] // Amber #F59E0B
    } else {
        [16u8, 185, 129] // Emerald #10B981
    };
    let dark_bg = [17u8, 22, 29];
    let lens_ring = [235u8, 242, 248];

    for y in 0..SIZE {
        for x in 0..SIZE {
            let fx = (x as f32 + 0.5) / SIZE as f32;
            let fy = (y as f32 + 0.5) / SIZE as f32;
            let dx = (fx - 0.5).abs();

            // Shield silhouette: flat/slightly arched top, tapering bottom below y = 0.45.
            let half_width = if fy < 0.12 {
                -1.0
            } else if fy <= 0.45 {
                0.36
            } else if fy <= 0.90 {
                let t = (fy - 0.45) / 0.45;
                0.36 * (1.0 - t * 0.92)
            } else {
                -1.0
            };

            let inside_shield = half_width > 0.0 && dx <= half_width;
            if !inside_shield {
                continue;
            }

            let border = (half_width - dx) < 0.07 || fy < 0.18 || (fy > 0.83 && dx > half_width * 0.4);
            let dist_center = ((fx - 0.5).powi(2) + (fy - 0.46).powi(2)).sqrt();
            let on_lens_ring = (dist_center - 0.14).abs() < 0.038;
            let on_lens_pupil = dist_center < 0.055;
            let on_slash = paused && ((fx - fy).abs() < 0.045) && fy > 0.22 && fy < 0.78;

            let color = if on_slash {
                accent
            } else if border {
                accent
            } else if on_lens_ring {
                lens_ring
            } else if on_lens_pupil {
                accent
            } else {
                dark_bg
            };

            let off = (y * SIZE + x) * 4;
            rgba[off] = color[0];
            rgba[off + 1] = color[1];
            rgba[off + 2] = color[2];
            rgba[off + 3] = 255;
        }
    }
    rgba
}

pub fn tray_icon(paused: bool) -> Result<tray_icon::Icon, tray_icon::BadIcon> {
    let rgba = generate_shield_rgba(paused);
    tray_icon::Icon::from_rgba(rgba, SIZE as u32, SIZE as u32)
}

pub fn window_icon_data() -> egui::IconData {
    egui::IconData {
        rgba: generate_shield_rgba(false),
        width: SIZE as u32,
        height: SIZE as u32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shield_icons_have_expected_size_and_differ_by_state() {
        let active = generate_shield_rgba(false);
        let paused = generate_shield_rgba(true);
        assert_eq!(active.len(), SIZE * SIZE * 4);
        assert_eq!(paused.len(), SIZE * SIZE * 4);
        assert_ne!(active, paused);
        assert!(tray_icon(false).is_ok());
        assert!(tray_icon(true).is_ok());
    }
}
