// The MXUs' arithmetic: E4M3 products accumulated into BF16. mxu0, the systolic array, rounds
// every multiply-accumulate; mxu1, the inner-product trees, rounds each output once.

// one systolic output: "partial" + a·w, a multiply-accumulate at a time in k order
pub fn systolic_dot(a: &[u8], w: &[u8], partial: u16) -> u16 {
    a.iter().zip(w).fold(partial, |acc, (&a, &w)| fma(a, w, acc))
}

// E4M3Mul: the product's sign, biased E5 exponent (0 for zero), and seven fraction bits
pub(crate) fn product(a: u8, b: u8) -> (u16, i64, u16) {
    let sign = u16::from((a ^ b) >> 7);
    let (ae, be) = (i64::from(a >> 3 & 15), i64::from(b >> 3 & 15));
    if ae == 0 || be == 0 {
        return (sign, 0, 0);
    }
    let sig = u16::from(8 | a & 7) * u16::from(8 | b & 7);
    let carry = sig >> 7;
    let frac = (if carry != 0 { sig } else { sig << 1 }) & 127;
    (sign, ae + be - 1 + i64::from(carry), frac)
}

// the systolic array's custom FMA, with its shift-right-jam rounding
fn fma(a: u8, b: u8, addend: u16) -> u16 {
    let (ps, pe, pm) = product(a, b);
    if pe == 0 {
        return addend;
    }
    let pe = pe + 114;
    let (ae, am, az) = (i64::from(addend >> 7 & 255), addend & 127, addend >> 15);
    if ae == 0 {
        return ps << 15 | (pe as u16) << 7 | pm;
    }
    let (p, q) = (i64::from(128 | pm) << 3, i64::from(128 | am) << 3);
    let (mut e, diff, sign, other, big, small) = if (pe, p) >= (ae, q) {
        (pe, pe - ae, ps, az, p, q)
    } else {
        (ae, ae - pe, az, ps, q, p)
    };
    let shift = diff.min(11);
    let mut sticky = i64::from(small & ((1 << shift) - 1) != 0);
    let small = small >> shift | sticky;
    let mut sig = if sign == other { big + small } else { big - small };
    if sig == 0 {
        return 0;
    }
    if sig & 2048 != 0 {
        sticky |= sig & 1;
        sig >>= 1;
        e = (e + 1) & 255;
    } else if sig & 1024 == 0 {
        let shift = (11 - bit_length(sig)).min(e);
        sig = (sig << shift) & 2047;
        e -= shift;
    }
    let up = sig & 4 != 0 && (sig & 3 != 0 || sticky != 0 || sig & 8 != 0);
    let mut frac = (sig >> 3 & 127) + i64::from(up);
    if frac == 128 {
        frac = 0;
        e = (e + 1) & 255;
    }
    if e > 254 {
        (e, frac) = (254, 127);
    }
    sign << 15 | (e as u16) << 7 | frac as u16
}

// AnchorAccumulationTree: one inner-product output, "partial" + a·w. The products and partial sum
// align to an anchor as integers, are summed exactly in an accumulator sized for K = a.len() terms
// (and truncated to it), and round to BF16 once, to nearest even.
pub fn inner_product_dot(a: &[u8], w: &[u8], partial: u16) -> u16 {
    // headroom keeps K + 1 aligned terms from overflowing: 7 bits, a 32-bit accumulator, at K = 32
    let headroom = bit_length(a.len() as i64 + 1) + 1;
    let width = 8 + headroom + 17;
    // where an 8-bit significand sits at the top of the accumulator
    let top = width - 8;
    let products: Vec<(u16, i64, u16)> = a.iter().zip(w).map(|(&a, &w)| product(a, w)).collect();
    let (pe, pm) = (i64::from(partial >> 7 & 255), partial & 127);
    let partial_exp = if partial & 0x7FFF != 0 { pe - 127 } else { -1024 };
    let anchor = (products.iter())
        .map(|&(_, e, _)| if e != 0 { e - 13 } else { -1024 })
        .fold(partial_exp, i64::max)
        + headroom;

    let mut total: i64 = 0;
    for &(s, e, m) in products.iter().filter(|&&(_, e, _)| e != 0) {
        let magnitude = shr(i64::from(128 | m) << top, anchor - (e - 13));
        total += if s != 0 { -magnitude } else { magnitude };
    }
    let shift = anchor - (pe - 127) - top;
    let sig = (if pe != 0 { 128 } else { 0 }) | i64::from(pm);
    let magnitude = if shift >= width || shift < -(width - 1) {
        0
    } else if shift >= 0 {
        sig >> shift
    } else {
        (sig << -shift) & ((1 << width) - 1)
    };
    total += if partial & 0x8000 != 0 { -magnitude } else { magnitude };
    // the accumulator is "width" bits, two's complement
    let half = 1 << (width - 1);
    let total = ((total + half) & ((1 << width) - 1)) - half;
    if total == 0 {
        return 0;
    }

    let (sign, magnitude) = (u16::from(total < 0), total.abs());
    let mut lead = bit_length(magnitude) - 1;
    let shift = (lead - 7).max(0);
    let (mut sig, remainder) = (magnitude >> shift, magnitude & ((1 << shift) - 1));
    // the RTL's INToRecFN normalizes sums shorter than eight bits
    sig <<= (7 - lead).max(0);
    if shift > 0 {
        let half = 1 << (shift - 1);
        if remainder > half || (remainder == half && sig & 1 != 0) {
            sig += 1;
        }
    }
    if sig >= 256 {
        sig >>= 1;
        lead += 1;
    }
    let exponent = lead + anchor - (width - 1) + 127;
    if exponent <= 0 {
        0
    } else if exponent >= 255 {
        sign << 15 | 0x7F7F
    } else {
        sign << 15 | (exponent as u16) << 7 | (sig & 127) as u16
    }
}

// bits needed to write non-negative "x"
pub(crate) fn bit_length(x: i64) -> i64 {
    i64::from(64 - x.leading_zeros())
}

// "x" >> "n" for non-negative x, as Python's integers shift: everything shifts out past 63
pub(crate) fn shr(x: i64, n: i64) -> i64 {
    if n >= 64 { 0 } else { x >> n }
}
