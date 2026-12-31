/*
 * // Copyright (c) Radzivon Bartoshyk 9/2025. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * // list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * // this list of conditions and the following disclaimer in the documentation
 * // and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * // contributors may be used to endorse or promote products derived from
 * // this software without specific prior written permission.
 * //
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * // AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * // IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
//! Gaussian expansion for large beta shapes near the mean.
//! The coefficients are generated and checked by notes/betaincf.py.

use super::{INV_SQRT_2PI, exp};
use crate::common::f_fmla;

// Integral of exp(-z*t-t^2/2) on the positive half-line, 0 <= z <= 16.
fn mills(z: f64) -> f64 {
    const P: [f64; 14] = [
        1.2533141373155003,
        2.5346532432777864,
        2.5461450982689895,
        1.6630830195319928,
        0.7828319000247369,
        0.2793529998944482,
        0.07760628202179144,
        0.01698824195068675,
        0.002933174022874897,
        0.0003954332490990505,
        4.061446476345319e-05,
        3.0270814316433777e-06,
        1.4805150298152315e-07,
        3.642385818593713e-09,
    ];
    const Q: [f64; 15] = [
        1.0,
        2.8202452506031195,
        3.781760006606571,
        3.2001950815170654,
        1.9121924449086207,
        0.8549670223185513,
        0.29558037664924475,
        0.08045970762918415,
        0.01737765746081377,
        0.0029734923846314763,
        0.00039845304575907676,
        4.0762516266434375e-05,
        3.0307238174619755e-06,
        1.4805150298152312e-07,
        3.642385818593713e-09,
    ];
    let p = P.iter().rev().fold(0., |p, &c| f_fmla(p, z, c));
    let q = Q.iter().rev().fold(0., |p, &c| f_fmla(p, z, c));
    p / q
}

#[inline(always)]
fn horner<const N: usize>(x: f64, c: [f64; N]) -> f64 {
    c.into_iter().fold(0., |p, v| f_fmla(p, x, v))
}

// Write u = ((a+b)*x-a)/h. For z=sign(u)*sqrt(2D), the beta
// density in z is proportional to exp(-z^2/2) * z/u. With k=(b-a)/s
// and t=ab/s^2, its nth series coefficient is P_n(t) * k^(n%2) / h^n.
// Integrate the Gaussian moments by parts, collecting terms of like
// parity. See notes/betaincf.py for the coefficient recurrence.
pub(super) fn correction(a: f64, b: f64, h: f64, z: f64) -> f64 {
    let s = a + b;
    let t = (a / s) * (b / s);
    let k = (b - a) / s;
    let inv = 1. / h;
    let r = inv * inv;
    let mut c = [0.; 14];
    c[0] = horner(t, [-0.3333333333333333]);
    c[1] = horner(t, [-0.08333333333333333, 0.08333333333333333]);
    c[2] = horner(t, [-0.007407407407407408, -0.014814814814814815]);
    c[3] = horner(
        t,
        [
            0.0011574074074074073,
            -0.0023148148148148147,
            0.0011574074074074073,
        ],
    );
    c[4] = horner(
        t,
        [
            -0.0001763668430335097,
            -0.0001763668430335097,
            0.0003527336860670194,
        ],
    );
    c[5] = horner(
        t,
        [
            0.0001787551440329218,
            1.9290123456790123e-05,
            0.0005362654320987655,
            -0.0001787551440329218,
        ],
    );
    c[6] = horner(
        t,
        [
            1.959631589261219e-05,
            0.0,
            -5.878894767783657e-05,
            3.919263178522438e-05,
        ],
    );
    c[7] = horner(
        t,
        [
            -2.185448510679992e-06,
            2.1280374289633547e-06,
            -6.4989344503233396e-06,
            8.741794042719968e-06,
            -2.185448510679992e-06,
        ],
    );
    c[8] = horner(
        t,
        [
            9.2703110535758e-07,
            3.2000717871774115e-07,
            -2.8701674792209774e-07,
            4.6351555267879e-06,
            -1.85406221071516e-06,
        ],
    );
    c[9] = horner(
        t,
        [
            -8.296711340953087e-07,
            -2.0235634358148075e-08,
            4.047126871629615e-08,
            4.128120036118395e-06,
            -4.148355670476543e-06,
            8.296711340953087e-07,
        ],
    );
    c[10] = horner(
        t,
        [
            -8.832976368413039e-08,
            -3.3159612492031333e-09,
            -3.3159612492031333e-09,
            -3.466871322381153e-07,
            6.183083457889128e-07,
            -1.7665952736826078e-07,
        ],
    );
    c[11] = horner(
        t,
        [
            6.707853543401498e-09,
            -6.285387379509914e-09,
            2.072882626384141e-09,
            -3.227186922533274e-08,
            6.66560692701234e-08,
            -4.024712126040899e-08,
            6.707853543401498e-09,
        ],
    );
    c[12] = horner(
        t,
        [
            -5.130904892120154e-09,
            -1.2547642482103691e-09,
            0.0,
            -1.3666121474890463e-09,
            4.3668615532660644e-08,
            -4.6178144029081385e-08,
            1.0261809784240309e-08,
        ],
    );
    c[13] = horner(
        t,
        [
            4.382036018453353e-09,
            4.2999061175650634e-11,
            -3.429626562767029e-11,
            1.2029438797897155e-10,
            3.0502255884470866e-08,
            -6.13055051971713e-08,
            3.067425212917347e-08,
            -4.382036018453353e-09,
        ],
    );
    let mut y = 0.;
    for n in (1..=14).rev() {
        let v = c[n - 1];
        y = f_fmla(y, z * inv, if n % 2 == 0 { v } else { v * k });
        if n > 2 {
            c[n - 3] = f_fmla((n - 1) as f64 * r, v, c[n - 3]);
        }
    }
    y * inv
}

pub(super) fn central(a: f64, b: f64, h: f64, z: f64, c: f64, d: f64) -> f64 {
    let y = correction(a, b, h, z);
    let t = mills(z.abs());
    let w = INV_SQRT_2PI * exp(-d);
    if z > 0. {
        1. - w * (t + exp(c) * y)
    } else {
        w * (t - exp(c) * y)
    }
}
