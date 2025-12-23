/// A simple Bit Vector with precomputed prefix sums for O(1) rank.
/// In a production environment, you would use a succinct library like `sucds`.
#[derive(Debug, Clone)]
struct BitVector {
    bits: Vec<bool>,
    rank_table: Vec<usize>, // Stores cumulative count of 1s
}

impl BitVector {
    fn new(bits: Vec<bool>) -> Self {
        let mut rank_table = Vec::with_capacity(bits.len() + 1);
        rank_table.push(0);
        let mut count = 0;

        for &b in &bits {
            if b {
                count += 1;
            }
            rank_table.push(count);
        }

        BitVector { bits, rank_table }
    }

    /// Returns the bit at index i
    fn access(&self, i: usize) -> bool {
        self.bits[i]
    }

    /// Returns the number of 1s in the range [0, i)
    fn rank1(&self, i: usize) -> usize {
        self.rank_table[i]
    }

    /// Returns the number of 0s in the range [0, i)
    fn rank0(&self, i: usize) -> usize {
        i - self.rank1(i)
    }

    fn len(&self) -> usize {
        self.bits.len()
    }
}

/// The Wavelet Tree Node
#[derive(Debug, Clone)]
struct Node {
    bit_vector: BitVector,
    left: Option<Box<Node>>,
    right: Option<Box<Node>>,
}

/// The Wavelet Tree Structure
#[derive(Debug, Clone)]
pub struct WaveletTree {
    root: Option<Node>,
    min_val: u64,
    max_val: u64,
}

impl WaveletTree {
    /// Create a new Wavelet Tree from a slice of u64
    pub fn new(data: &[u64]) -> Self {
        if data.is_empty() {
            return WaveletTree {
                root: None,
                min_val: 0,
                max_val: 0,
            };
        }

        let min_val = *data.iter().min().unwrap();
        let max_val = *data.iter().max().unwrap();

        let root = WaveletTree::build(data, min_val, max_val);

        WaveletTree {
            root: Some(root),
            min_val,
            max_val,
        }
    }

    /// Recursive builder function
    fn build(data: &[u64], low: u64, high: u64) -> Node {
        // Base case: if range is a single value, we are at a leaf.
        // However, standard WT implementation usually stops when low == high.
        // But since we need bit vectors at every step to steer, we process
        // until low == high.

        if low == high {
            return Node {
                bit_vector: BitVector::new(vec![]), // Empty at leaf
                left: None,
                right: None,
            };
        }

        let mid = low + (high - low) / 2;
        let mut bits = Vec::with_capacity(data.len());
        let mut left_data = Vec::new();
        let mut right_data = Vec::new();

        for &val in data {
            if val <= mid {
                bits.push(false); // 0 goes left
                left_data.push(val);
            } else {
                bits.push(true); // 1 goes right
                right_data.push(val);
            }
        }

        let left_child = if !left_data.is_empty() {
            Some(Box::new(WaveletTree::build(&left_data, low, mid)))
        } else {
            None
        };

        let right_child = if !right_data.is_empty() {
            Some(Box::new(WaveletTree::build(&right_data, mid + 1, high)))
        } else {
            None
        };

        Node {
            bit_vector: BitVector::new(bits),
            left: left_child,
            right: right_child,
        }
    }

    /// Public Rank: count occurrences of `value` in data[0..index]
    pub fn rank(&self, value: u64, index: usize) -> usize {
        if let Some(ref root) = self.root {
            // Range check
            if value < self.min_val || value > self.max_val {
                return 0;
            }
            return self.rank_recursive(root, value, index, self.min_val, self.max_val);
        }
        0
    }

    fn rank_recursive(&self, node: &Node, value: u64, index: usize, low: u64, high: u64) -> usize {
        if low == high {
            return index;
        }

        let mid = low + (high - low) / 2;

        if value <= mid {
            // Go Left (0)
            // The new index is the number of 0s up to the current index
            let new_index = node.bit_vector.rank0(index);
            if let Some(ref left) = node.left {
                return self.rank_recursive(left, value, new_index, low, mid);
            }
        } else {
            // Go Right (1)
            // The new index is the number of 1s up to the current index
            let new_index = node.bit_vector.rank1(index);
            if let Some(ref right) = node.right {
                return self.rank_recursive(right, value, new_index, mid + 1, high);
            }
        }
        0
    }

    /// Public Access: retrieve the value at `index`
    pub fn access(&self, index: usize) -> Option<u64> {
        if let Some(ref root) = self.root {
            // If index is out of bounds of the original array length
            if index >= root.bit_vector.len() {
                return None;
            }
            return Some(self.access_recursive(root, index, self.min_val, self.max_val));
        }
        None
    }

    fn access_recursive(&self, node: &Node, index: usize, low: u64, high: u64) -> u64 {
        if low == high {
            return low;
        }

        let mid = low + (high - low) / 2;
        let bit = node.bit_vector.access(index);

        if !bit {
            // It's a 0, go Left.
            // Map index: how many 0s precede this index?
            let new_index = node.bit_vector.rank0(index);
            if let Some(ref left) = node.left {
                return self.access_recursive(left, new_index, low, mid);
            }
        } else {
            // It's a 1, go Right.
            // Map index: how many 1s precede this index?
            let new_index = node.bit_vector.rank1(index);
            if let Some(ref right) = node.right {
                return self.access_recursive(right, new_index, mid + 1, high);
            }
        }
        // Should not be reached if logic is correct
        low
    }
}

fn main() {
    // Example Sequence: 5, 1, 0, 4, 1, 0, 5, 2
    let data = vec![5, 1, 0, 4, 1, 0, 5, 2];
    println!("Original Data: {:?}", data);

    let wt = WaveletTree::new(&data);

    // Test 1: Access (Reconstruct the array)
    println!("\n--- Testing Access ---");
    for i in 0..data.len() {
        let val = wt.access(i).unwrap();
        println!("Index {}: {} (Expected: {})", i, val, data[i]);
        assert_eq!(val, data[i]);
    }

    // Test 2: Rank
    println!("\n--- Testing Rank ---");
    // Count how many times '1' appears in the first 5 elements (indices 0 to 4: 5,1,0,4,1)
    // It appears twice (at index 1 and 4).
    let rank_query = wt.rank(1, 5);
    println!("Rank of 1 in data[0..5]: {} (Expected: 2)", rank_query);
    assert_eq!(rank_query, 2);

    // Count how many times '5' appears in the whole array
    let rank_query_5 = wt.rank(5, data.len());
    println!("Rank of 5 in total: {} (Expected: 2)", rank_query_5);
    assert_eq!(rank_query_5, 2);

    // Count '99' (not in array)
    let rank_query_99 = wt.rank(99, data.len());
    println!("Rank of 99 in total: {} (Expected: 0)", rank_query_99);
    assert_eq!(rank_query_99, 0);
}
