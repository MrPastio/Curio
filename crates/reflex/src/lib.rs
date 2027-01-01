//! Reflex — тело, которое не проигрывает анимацию, а держится на ногах само.
//!
//! Слои снизу вверх: `body` (кости, массы, мышцы), `shape` и `world` (касания, трение, среда),
//! `human` (человек по антропометрии), `nerve` (задержки нервов и мышц), `mind` (рефлексы: равновесие, шаг, падение, хват, боль, подъём).

pub mod body;
pub mod human;
pub mod math;
pub mod mind;
pub mod nerve;
pub mod shape;
pub mod stage;
pub mod trial;
pub mod world;
