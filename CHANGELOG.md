# Changelog

## [0.7.1](https://github.com/Braveheart-Chess/braveheart-trainer/compare/v0.7.0...v0.7.1) (2026-12-18)


### Bug Fixes

* **gpu:** validate managed image inputs before building ([#55](https://github.com/Braveheart-Chess/braveheart-trainer/issues/55)) ([9c86017](https://github.com/Braveheart-Chess/braveheart-trainer/commit/9c860174cf20d01ecf9e767d5c9309e7d9e202a8))

## [0.7.0](https://github.com/Braveheart-Chess/braveheart-trainer/compare/v0.6.0...v0.7.0) (2026-12-16)


### Features

* **gpu:** prepare private image publication for managed training ([#53](https://github.com/Braveheart-Chess/braveheart-trainer/issues/53)) ([97ec723](https://github.com/Braveheart-Chess/braveheart-trainer/commit/97ec723279b10ace85ba303084fe920eddb8ffd6))

## [0.6.0](https://github.com/Braveheart-Chess/braveheart-trainer/compare/v0.5.1...v0.6.0) (2026-12-16)


### Features

* **trainer:** add managed GPU checkpoint handoff and independent NNUE inspection ([#51](https://github.com/Braveheart-Chess/braveheart-trainer/issues/51)) ([41eb5a4](https://github.com/Braveheart-Chess/braveheart-trainer/commit/41eb5a42673a85ea7e75e78c12da1f4bbe6f8238))

## [0.5.1](https://github.com/Braveheart-Chess/braveheart-trainer/compare/v0.5.0...v0.5.1) (2026-12-15)


### Bug Fixes

* **deps:** replace yanked serde pins with 1.0.230 in both workspaces ([#49](https://github.com/Braveheart-Chess/braveheart-trainer/issues/49)) ([a850d78](https://github.com/Braveheart-Chess/braveheart-trainer/commit/a850d78d27c0061a16081a6a1d41bc6cb9b95b70))

## [0.5.0](https://github.com/Braveheart-Chess/braveheart-trainer/compare/v0.4.0...v0.5.0) (2026-12-14)


### Features

* **trainer:** connect the synthetic restore workload to the jaws guard and inspector ([#42](https://github.com/Braveheart-Chess/braveheart-trainer/issues/42)) ([adb305f](https://github.com/Braveheart-Chess/braveheart-trainer/commit/adb305f56c88d18438a4fc5296db9d8777887290))

## [0.4.0](https://github.com/Braveheart-Chess/braveheart-trainer/compare/v0.3.2...v0.4.0) (2026-12-14)


### Features

* **trainer:** restore complete checkpoints across training attempts ([a91eb45](https://github.com/Braveheart-Chess/braveheart-trainer/commit/a91eb458bdd4e11575123a9283061845442c7d17))

## [0.3.2](https://github.com/Braveheart-Chess/braveheart-trainer/compare/v0.3.1...v0.3.2) (2026-11-30)


### Documentation

* **repo:** name JWall Engineering LLC as the copyright holder ([#34](https://github.com/Braveheart-Chess/braveheart-trainer/issues/34)) ([81cdf4f](https://github.com/Braveheart-Chess/braveheart-trainer/commit/81cdf4f3a82a22b0c7cb2176f76869082ce263b1))

## [0.3.1](https://github.com/Braveheart-Chess/braveheart-trainer/compare/v0.3.0...v0.3.1) (2026-11-29)


### Bug Fixes

* **deps:** pin the engine crates to v0.55.1 in both workspaces and bump them together ([#30](https://github.com/Braveheart-Chess/braveheart-trainer/issues/30)) ([929c555](https://github.com/Braveheart-Chess/braveheart-trainer/commit/929c5550714fa3f1a715d2d63b89c81ae6fe1ef2))
* **repo:** let dependabot's capitalised bump titles pass ([#27](https://github.com/Braveheart-Chess/braveheart-trainer/issues/27)) ([61d371b](https://github.com/Braveheart-Chess/braveheart-trainer/commit/61d371b0dfb069f13ead72b7a7f009e47ce5d5be))

## [0.3.0](https://github.com/Braveheart-Chess/braveheart-trainer/compare/v0.2.1...v0.3.0) (2026-11-21)


### Features

* move Train and GPU smoke to the production account's buckets ([#18](https://github.com/Braveheart-Chess/braveheart-trainer/issues/18)) ([8aaed23](https://github.com/Braveheart-Chess/braveheart-trainer/commit/8aaed23a85b7c681b3051928af2f8c331aa2bb1c))


### Documentation

* record the copy of the nets to the production account and its audit ([#16](https://github.com/Braveheart-Chess/braveheart-trainer/issues/16)) ([eb362de](https://github.com/Braveheart-Chess/braveheart-trainer/commit/eb362de7189dffc2db493f6c1459464682cfe50a))
* record the first GPU smoke test from this repository, after the cutover ([#13](https://github.com/Braveheart-Chess/braveheart-trainer/issues/13)) ([41858a7](https://github.com/Braveheart-Chess/braveheart-trainer/commit/41858a79cb2c7c7a7eb5631487cadcb027d86682))
* record the first production GPU smoke test after the cutover ([#19](https://github.com/Braveheart-Chess/braveheart-trainer/issues/19)) ([2221af1](https://github.com/Braveheart-Chess/braveheart-trainer/commit/2221af1bc3a0fcfe53dbae3f4a23e509c90c8245))

## [0.2.1](https://github.com/Braveheart-Chess/braveheart-trainer/compare/v0.2.0...v0.2.1) (2026-11-16)


### Documentation

* open the readme with the organisation banner ([#8](https://github.com/Braveheart-Chess/braveheart-trainer/issues/8)) ([6512458](https://github.com/Braveheart-Chess/braveheart-trainer/commit/65124588d01ad0003ae3767421b5214391121e7d))
* record the nets' copy to this bucket and its audit; nets.md is the ledger now ([#10](https://github.com/Braveheart-Chess/braveheart-trainer/issues/10)) ([f2a5115](https://github.com/Braveheart-Chess/braveheart-trainer/commit/f2a5115cd4ae7744d862382f37294366ebd2c317))

## [0.2.0](https://github.com/Braveheart-Chess/braveheart-trainer/compare/v0.1.0...v0.2.0) (2026-11-16)


### Features

* declare the nets dataset, versioned, read by self-play's relabel tasks ([#5](https://github.com/Braveheart-Chess/braveheart-trainer/issues/5)) ([4308b46](https://github.com/Braveheart-Chess/braveheart-trainer/commit/4308b469dfe58edc2843d6b26d380ef039b2195c))
* port Train and GPU smoke to this project, both buckets and the pinned engine ([#6](https://github.com/Braveheart-Chess/braveheart-trainer/issues/6)) ([d2d2304](https://github.com/Braveheart-Chess/braveheart-trainer/commit/d2d2304b2b910e638cb2ab0027a27fa8f6a30961))

## 0.1.0 (2026-11-16)


### Features

* build standalone against the engine at v0.54.0, with CI and the repo conventions ([#1](https://github.com/Braveheart-Chess/braveheart-trainer/issues/1)) ([a03dc39](https://github.com/Braveheart-Chess/braveheart-trainer/commit/a03dc3941d826781dcb5366bf8e42f226bd025b9))
