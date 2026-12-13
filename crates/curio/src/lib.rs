//! Curio — движок рисованной 2D-анимации.
//!
//! Модули: [`core`] (время, кривые, шум), [`ink`] (кривые и линия с нажимом), [`img`] (растровые
//! операции), [`raster`] (растр объёмных фигур), [`rng`] (генератор как в NumPy).

pub mod core;
pub mod img;
pub mod ink;
pub mod leaf;
pub mod np;
pub mod paint;
pub mod par;
pub mod post;
pub mod qc;
pub mod raster;
pub mod rng;
pub mod warp;
mod ziggurat;
