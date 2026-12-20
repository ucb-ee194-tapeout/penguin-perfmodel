use crate::mxu::{bit_length, product, shr};

fn masked(value: i64, bits: i64) -> u64 {
    (value as u64) & ((1u64 << bits) - 1)
}

// The node values inner_product_dot passes through, in order: products, products aligned to the
// anchor, aligned partial sum, each adder-tree level, and the final sum.
pub fn inner_product_nodes(a: &[u8], w: &[u8], partial: u16, nodes: &mut Vec<u64>) {
    let headroom = bit_length(a.len() as i64 + 1) + 1;
    let width = 8 + headroom + 17;
    let top = width - 8;
    let products: Vec<(u16, i64, u16)> = a.iter().zip(w).map(|(&a, &w)| product(a, w)).collect();
    let (partial_exponent, partial_fraction) = (i64::from(partial >> 7 & 255), partial & 127);
    let partial_unbiased = if partial & 0x7FFF != 0 { partial_exponent - 127 } else { -1024 };
    let anchor = products.iter()
        .map(|&(_, exponent, _)| if exponent != 0 { exponent - 13 } else { -1024 })
        .fold(partial_unbiased, i64::max)
        + headroom;

    let aligned: Vec<i64> = products.iter()
        .map(|&(sign, exponent, fraction)| {
            if exponent == 0 {
                return 0;
            }
            let magnitude = shr(i64::from(128 | fraction) << top, anchor - (exponent - 13));
            if sign != 0 { -magnitude } else { magnitude }
        })
        .collect();

    let shift = anchor - (partial_exponent - 127) - top;
    let significand = (if partial_exponent != 0 { 128 } else { 0 }) | i64::from(partial_fraction);
    let partial_magnitude = if shift >= width || shift < -(width - 1) {
        0
    } else if shift >= 0 {
        significand >> shift
    } else {
        (significand << -shift) & ((1 << width) - 1)
    };
    let aligned_partial = if partial & 0x8000 != 0 { -partial_magnitude } else { partial_magnitude };

    nodes.extend(products.iter().map(|&(sign, exponent, fraction)| {
        u64::from(sign) << 12 | (exponent as u64) << 7 | u64::from(fraction)
    }));
    nodes.extend(aligned.iter().map(|&term| masked(term, width)));
    nodes.push(masked(aligned_partial, width));
    let (mut level, mut bits) = (aligned, width);
    while level.len() > 1 {
        level = level.chunks(2).map(|pair| pair.iter().sum()).collect();
        bits += 1;
        nodes.extend(level.iter().map(|&sum| masked(sum, bits)));
    }
    nodes.push(masked(level[0] + aligned_partial, width));
}

pub fn toggles(previous: &[u64], current: &[u64]) -> u64 {
    previous.iter().zip(current).map(|(a, b)| u64::from((a ^ b).count_ones())).sum()
}
