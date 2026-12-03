//! CTC forced alignment: the most likely path of a known label sequence through per-frame
//! log-probabilities (Viterbi over the label sequence interleaved with blanks).

/// First frame of each label of `labels` (column indices into `emissions`, a row-major
/// `[frames, columns]` matrix of log-probabilities whose column 0 is the blank) on the best CTC
/// path, or `None` when the frames cannot hold the labels.
#[must_use]
pub fn align(emissions: &[f32], columns: usize, labels: &[usize]) -> Option<Vec<usize>> {
    if columns == 0 || labels.is_empty() {
        return None;
    }
    let frames = emissions.len() / columns;
    let repeats = labels.windows(2).filter(|w| w.first() == w.get(1)).count();
    if frames < labels.len() + repeats {
        return None;
    }
    // Extended states: blank, l0, blank, l1, …, blank.
    let states = 2 * labels.len() + 1;
    let label = |s: usize| {
        if s.is_multiple_of(2) {
            0
        } else {
            labels.get(s / 2).copied().unwrap_or(0)
        }
    };
    let emit = |t: usize, s: usize| {
        emissions
            .get(t * columns + label(s))
            .copied()
            .unwrap_or(f32::NEG_INFINITY)
    };
    let mut score = vec![f32::NEG_INFINITY; states];
    let mut from = vec![0_u8; frames * states];
    for (s, slot) in score.iter_mut().take(2).enumerate() {
        *slot = emit(0, s);
    }
    let mut next = vec![f32::NEG_INFINITY; states];
    for t in 1..frames {
        for s in 0..states {
            let stay = score.get(s).copied().unwrap_or(f32::NEG_INFINITY);
            let step = s
                .checked_sub(1)
                .and_then(|p| score.get(p))
                .copied()
                .unwrap_or(f32::NEG_INFINITY);
            let skip = if s % 2 == 1 && s >= 2 && label(s) != label(s - 2) {
                score.get(s - 2).copied().unwrap_or(f32::NEG_INFINITY)
            } else {
                f32::NEG_INFINITY
            };
            let (best, back) = [(stay, 0_u8), (step, 1), (skip, 2)].into_iter().fold(
                (f32::NEG_INFINITY, 0),
                |acc, c| if c.0 > acc.0 { c } else { acc },
            );
            if let Some(slot) = next.get_mut(s) {
                *slot = best + emit(t, s);
            }
            if let Some(slot) = from.get_mut(t * states + s) {
                *slot = back;
            }
        }
        std::mem::swap(&mut score, &mut next);
    }
    let last = states - 1;
    let mut s = if score.get(last - 1).copied().unwrap_or(f32::NEG_INFINITY)
        > score.get(last).copied().unwrap_or(f32::NEG_INFINITY)
    {
        last - 1
    } else {
        last
    };
    if score.get(s).is_none_or(|v| v.is_infinite()) {
        return None;
    }
    let mut first = vec![0_usize; labels.len()];
    for t in (0..frames).rev() {
        if s % 2 == 1
            && let Some(slot) = first.get_mut(s / 2)
        {
            *slot = t;
        }
        if t == 0 {
            break;
        }
        s -= usize::from(from.get(t * states + s).copied().unwrap_or(0));
    }
    Some(first)
}

#[cfg(test)]
mod tests {
    use super::align;

    /// Log-probabilities that make `best` the likely column of each frame.
    fn emissions(best: &[usize], columns: usize) -> Vec<f32> {
        best.iter()
            .flat_map(|&b| (0..columns).map(move |c| if c == b { -0.1 } else { -5.0 }))
            .collect()
    }

    #[test]
    fn test_should_find_the_first_frame_of_each_label() {
        let e = emissions(&[0, 1, 1, 0, 0, 2, 0, 1, 0], 3);
        assert_eq!(align(&e, 3, &[1, 2, 1]), Some(vec![1, 5, 7]));
    }

    #[test]
    fn test_should_separate_repeated_labels_with_a_blank() {
        let e = emissions(&[1, 1, 0, 1, 0], 2);
        assert_eq!(align(&e, 2, &[1, 1]), Some(vec![0, 3]));
        assert_eq!(align(&emissions(&[1, 1], 2), 2, &[1, 1, 1]), None);
    }
}
