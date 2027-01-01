//! Curio — движок рисованной 2D-анимации.
//!
//! Модули:
//! - [`rng`] — генератор как `numpy.random.default_rng`, [`np`] — вычисления в порядке NumPy;
//! - [`core`] — время, кривые, шум; [`ink`] — кривые, SVG-пути и линия с нажимом;
//! - [`geometry`] — сечения фигур и нормали сетки, [`fabric`] — столкновения, растяжение и трение ткани;
//! - [`flesh`] — мышцы и кожа: поле расстояния, сетка поверхности, линии контура;
//! - [`rig`] — кинематика суставов, [`hand`] — пальцы, хват и поля расстояния предметов;
//! - [`audio`] — K-фильтр, уровни, ограничение пиков, свёртка и спектральный поток;
//! - [`img`] — размытие по Гауссу, ресемплинг, свёртки, Собель; [`raster`] — растр объёмных фигур;
//! - [`leaf`] — холст cairo со стеком преобразований; [`warp`] — камера, `warpAffine`, `remap`;
//! - [`paint`] — маски, объёмный свет и наложение краски; [`post`] — цвет, свечение, зерно, бумага;
//! - [`qc`] — проверка ролика на рябь; [`par`] — параллельность, безопасная при `fork`.

pub mod audio;
pub mod core;
pub mod dynamics;
pub mod fabric;
pub mod flesh;
pub mod geometry;
pub mod hand;
pub mod img;
pub mod ink;
pub mod leaf;
pub mod np;
pub mod paint;
pub mod par;
pub mod post;
pub mod qc;
pub mod raster;
pub mod rig;
pub mod rng;
pub mod warp;
mod ziggurat;
