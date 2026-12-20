use rtl_math::activity::{inner_product_nodes, toggles};

// Bit toggles across every mxu1 lane's nodes between consecutive streamed rows. The previous matmul's
// last row carries over, the very first row is charged like the second
pub fn lane_toggles(act: &[u8], weights: &[u8], partial: &[u16], width: usize, previous: &mut Option<Vec<u64>>) -> f64 {
    let row_nodes = |r: usize| {
        let mut nodes = Vec::new();
        let activations = &act[r * width..(r + 1) * width];
        for lane in 0..width {
            let lane_weights = &weights[lane * width..(lane + 1) * width];
            inner_product_nodes(activations, lane_weights, partial[r * width + lane], &mut nodes);
        }
        nodes
    };
    let rows: Vec<Vec<u64>> = (0..width).map(row_nodes).collect();
    let first = match previous.as_ref() {
        Some(last) => toggles(last, &rows[0]),
        None => toggles(&rows[0], &rows[1]),
    };
    let rest: u64 = rows.windows(2).map(|pair| toggles(&pair[0], &pair[1])).sum();
    *previous = rows.last().cloned();
    (first + rest) as f64
}
