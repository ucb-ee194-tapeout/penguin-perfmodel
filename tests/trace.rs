// Pipeline trace: stages derived from committed plans, written as Kanata.
use npu_model_rs::hardware::exu::{ExecutionUnit, FunctionalModel};
use npu_model_rs::hardware::trace::{Stage, Traced, kanata, stages};
use npu_model_rs::hardware::vpu::{VectorUnit, VpuConfig};
use npu_model_rs::isa::arch_state::Fault;
use npu_model_rs::isa::{Instruction as I, XReg, mp};

struct NoRegs;

impl FunctionalModel for NoRegs {
    fn xreg(&self, _: XReg) -> u32 {
        0
    }

    fn dma_base(&self) -> u32 {
        0
    }

    fn pc(&self) -> u32 {
        0
    }

    fn fetch(&mut self) -> Option<I> {
        None
    }

    // only planned, never executed
    fn execute(&mut self, _: &I, _: u32) -> Result<Option<u32>, Fault> {
        Ok(None)
    }

    fn set_pc(&mut self, _: u32) {}
}

#[test]
fn a_vadd_reads_computes_and_writes() {
    let vadd = I::VaddBf16 { vd: mp(0), vs1: mp(2), vs2: mp(4) };
    let plan = VectorUnit::new(VpuConfig::default(32)).plan(&vadd, &NoRegs).unwrap().remove(0);
    // fetched at 9, ready at 10, issued at 12
    let got: Vec<(String, u64, u64)> =
        stages(&vadd, &plan, 9, 10, 12).into_iter().map(|s| (s.name, s.start, s.end)).collect();
    let want = [
        ("fetch", 9, 10),
        ("wait", 10, 12),
        ("issue", 12, 13),
        ("mrf read", 12, 44), // m2, then m3, alongside m4 and m5
        ("mrf read", 44, 76),
        ("mrf read", 12, 44),
        ("mrf read", 44, 76),
        ("mrf write", 14, 46),
        ("mrf write", 46, 78),
        ("LaneBox(AddSub)", 13, 77),
        ("compute", 13, 77),
    ];
    let want: Vec<_> = want.iter().map(|&(n, s, e)| (n.to_owned(), s, e)).collect();
    assert_eq!(got, want);
}

#[test]
fn kanata_log_structure() {
    let stage = |name: &str, start, end| Stage { name: name.to_owned(), start, end };
    let t = Traced {
        id: 0,
        pc: 4,
        insn: I::Ecall {},
        stages: vec![stage("fetch", 0, 1), stage("issue", 1, 2), stage("mrf read", 1, 3)],
    };
    let log = kanata(&[t]);
    let lines: Vec<&str> = log.lines().collect();
    assert_eq!(
        lines,
        [
            "Kanata\t0004",
            "C=\t0",
            "I\t0\t0\t0",
            "L\t0\t0\t    4: ecall",
            "S\t0\t0\tfetch",
            "C\t1",
            "E\t0\t0\tfetch",
            "S\t0\t0\tissue",
            "S\t0\t1\tmrf read", // overlaps issue: a second lane
            "C\t1",
            "E\t0\t0\tissue",
            "C\t1",
            "E\t0\t1\tmrf read",
            "R\t0\t0\t0",
        ]
    );
}
