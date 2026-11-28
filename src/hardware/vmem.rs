// VMEM geometry: contiguous banks of lines. Each bank is one SRAM that serves one access a cycle,
// read or write. Addresses here are byte offsets into VMEM.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmemConfig {
    pub line_bytes: u32,
    pub bank_bytes: u32,
    pub banks: u8,
}

impl Default for VmemConfig {
    // the RTL's six contiguous 256 KiB banks of 32-byte lines
    fn default() -> Self {
        Self { line_bytes: 32, bank_bytes: 256 * 1024, banks: 6 }
    }
}

impl VmemConfig {
    pub fn bytes(&self) -> u64 {
        u64::from(self.bank_bytes) * u64::from(self.banks)
    }

    pub fn lines(&self) -> u64 {
        self.bytes() / u64::from(self.line_bytes)
    }

    pub fn bank(&self, byte: u64) -> u8 {
        (byte / u64::from(self.bank_bytes)) as u8
    }

    // bits of a byte address the hardware keeps; higher bits wrap
    pub fn byte_bits(&self) -> u32 {
        (self.bytes() - 1).ilog2() + 1
    }

    // bits of a line address the hardware keeps; higher bits wrap
    pub fn line_bits(&self) -> u32 {
        self.byte_bits() - self.line_bytes.ilog2()
    }

    // a byte address as the hardware keeps it
    pub fn wrap_byte(&self, addr: u64) -> u64 {
        addr & ((1 << self.byte_bits()) - 1)
    }

    // the line a 32-bit word address falls in, as the hardware keeps it
    pub fn line_of_word(&self, word: u64) -> u64 {
        (word * 4 / u64::from(self.line_bytes)) & ((1 << self.line_bits()) - 1)
    }
}
