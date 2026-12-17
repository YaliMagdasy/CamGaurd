use global_hotkey::hotkey::{Code, HotKey, Modifiers};
use global_hotkey::GlobalHotKeyManager;

/// Keeps the global hotkey registration (`Ctrl+Shift+P`) alive for the application lifetime.
pub struct HotkeyHandle {
    _manager: GlobalHotKeyManager,
    pub toggle_pause_id: u32,
}

pub fn default_pause_hotkey() -> HotKey {
    HotKey::new(Some(Modifiers::CONTROL | Modifiers::SHIFT), Code::KeyP)
}

impl HotkeyHandle {
    pub fn register_default_pause() -> Result<Self, String> {
        let manager = GlobalHotKeyManager::new().map_err(|e| e.to_string())?;
        let hotkey = default_pause_hotkey();
        let id = hotkey.id();
        manager.register(hotkey).map_err(|e| e.to_string())?;
        Ok(Self {
            _manager: manager,
            toggle_pause_id: id,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_hotkey_id_is_deterministic() {
        let h1 = default_pause_hotkey();
        let h2 = default_pause_hotkey();
        assert_eq!(h1.id(), h2.id());
    }
}
