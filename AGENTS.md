# CamGuard Versioning Rule

Always update `[workspace.package].version` in `Cargo.toml` as the app progresses before committing feature or fix changes. All crates inherit `version.workspace = true`, and the UI displays `CARGO_PKG_VERSION`.

Use Semantic Versioning:
- **Patch** (`0.x.Y` → `0.x.(Y+1)`): bug fixes, polish, and performance optimizations.
- **Minor** (`0.X.y` → `0.(X+1).0`): new user-facing features, defense modules, or major additions (e.g., GPU offloading, new UI stats).
- **Major** (`X.y.z` → `(X+1).0.0`): breaking changes or the `1.0.0` milestone.

After bumping the version, rebuild/update `Cargo.lock` as needed and include the version bump in the commit.
