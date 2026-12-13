// gen11to12: translate an Intel Gen11 (Ice Lake) EU kernel binary into a
// Gen12 (Tiger Lake, IGA Platform::XE "12p1") kernel binary.
//
// Pipeline (see PLAN.md, "Shader translator spec"):
//   1. decode Gen11 bits with IGA into IGA IR
//   2. rebuild every instruction against the XE opcode tables
//        sends/sendsc -> send/sendc (SFID moves out of ExDesc[3:0])
//        wait n0      -> sync.bar
//   3. TGL workarounds that must be in place before scoreboarding
//        Wa_14015360517, Wa_14010017096
//   4. software scoreboarding with IGA's SWSBAnalyzer
//        (our patched copy also implements Wa_1407528679 part B)
//   5. TGL workarounds on the scheduled code: Wa_14013672992
//   6. encode for XE, then decode the result again as a self-check
//
// Wa_1407528679 part A (predicating NoMask sends under divergent control
// flow) needs a free flag register; for now sites are only counted.

#include "Backend/GED/Interface.hpp"
#include "ErrorHandler.hpp"
#include "Frontend/Formatter.hpp"
#include "IR/Checker/IRChecker.hpp"
#include "IR/Kernel.hpp"
#include "IR/Messages.hpp"
#include "IR/SWSBSetter.hpp"
#include "api/iga.h"

#include <algorithm>
#include <climits>
#include <set>
#include <tuple>
#include <bitset>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <functional>
#include <vector>

using namespace iga;

namespace {

struct Report {
  std::vector<std::string> errors;
  std::vector<std::string> warnings;
  int instsIn = 0, instsOut = 0;
  int sendsMerged = 0, waitsToSyncBar = 0, a0ExDescSfids = 0;
  int waFirstInst = 0, waAccClear = 0, waEotSync = 0, arfRegDist1 = 0;
  int nomaskSendsInCF = 0; // Wa_1407528679 part A sites (not fixed yet)
  int nomaskNested = 0, nomaskNestedPred = 0; // NoMask insts at depth >= 2
  int waFusedSegments = 0, waFusedGuarded = 0, waFusedUnguarded = 0;
  int waFusedSaves = 0, waFusedHarmless = 0;
  int waFusedSaveFlags = 0, waFusedDstTemps = 0, waFusedRedirects = 0;
  int waFusedPredKills = 0; // PREDP: predicated NoMask instructions protected
  int jmpiPredToGoto = 0, jmpiUncondToGoto = 0, jmpiUniform = 0, jmpiWidened = 0;
  int jipRetargets = 0, cfWidth = 0;
  int fdivLowered = 0, fdivScratch = 0;
  int powLowered = 0, powScratch = 0;
  int nfRetyped = 0;   // accumulator operands :nf -> :f
  int liveTemps = 0;   // lowering temps taken from bytes dead at that point
  int deadDropped = 0; // unreachable Gen11 instructions not emitted
  bool indirectBounded = false; // scratch chosen under the a0 assumption
  bool verified = false;        // gen12 output matched gen11 (step 7)
  size_t bytesIn = 0, bytesOut = 0;

  void error(PC pc, const std::string &m) {
    errors.push_back("pc " + std::to_string(pc) + ": " + m);
  }
  void warn(PC pc, const std::string &m) {
    warnings.push_back("pc " + std::to_string(pc) + ": " + m);
  }
};

static std::string fmt(const Model &m, const Instruction &i) {
  ErrorHandler eh;
  std::stringstream ss;
  FormatOpts fo(m);
  fo.printInstBits = false;
  FormatInstruction(eh, ss, fo, i);
  return ss.str();
}

class Translator {
public:
  Translator(int simd, Report &rep)
      : m11(Model::LookupModelRef(Platform::GEN11)),
        m12(Model::LookupModelRef(Platform::XE)), m_simd(simd), r(rep) {}

  // returns true and fills out on success
  bool run(const void *bits, size_t len, std::vector<uint8_t> &out,
           std::string *asm11, std::string *asm12) {
    r.bytesIn = len;
    ErrorHandler eh11;
    std::unique_ptr<Kernel> k11(
        ged::Decode(m11, DecoderOpts(false), eh11, bits, len));
    if (!k11 || eh11.hasErrors()) {
      for (auto &d : eh11.getErrors())
        r.error(d.at.offset, "gen11 decode: " + d.message);
      return false;
    }
    if (asm11)
      *asm11 = format(m11, *k11, bits);
    r.instsIn = (int)k11->getInstructionCount();
    m_k11 = k11.get();
    scanGrfUse(*k11);
    if (!checkNfAcc(*k11))
      return false;

    Kernel k12(m12);
    if (!rebuild(*k11, k12))
      return false;

    if (const char *m = getenv("XLAT_TEST_MUTATE"))
      testMutate(k12, atoi(m)); // self-test of step 7 only
    if (getenv("XLAT_DUMP_JMPI"))
      analyzeJmpi(k12);
    if (getenv("XLAT_DUMP_JIPCHECK")) {
      LinK L = linK(k12);
      auto bad = jipViolations(L);
      printf("JIPCHECK before=%zu\n", bad.size());
      for (auto &bv : bad)
        printf("JIPCHECK  pc=%d %s -> park %d\n", (int)L.v[bv.first]->getPC(),
               L.v[bv.first]->getOpSpec().mnemonic.str().c_str(), bv.second);
    }
    if (!getenv("XLAT_KEEP_JMPI") && !convertJmpi(k12))
      return false;
    if (const char *m = getenv("XLAT_TEST_MUTATE_CF"))
      testMutateCf(k12, m); // self-test of verifyCf / jmpiFlagDiff only
    countNoMaskSendsInControlFlow(k12);
    if (!waNoMaskFusedEu(k12)) // Wa_1407528679 part A
      return false;
    if (const char *m = getenv("XLAT_TEST_MUTATE_GUARD"))
      testMutateGuard(k12, atoi(m)); // self-test of verifyGuards only
    if (const char *m = getenv("XLAT_TEST_MUTATE_FUSED"))
      testMutateFused(k12, m); // self-test of verifyGuards only
    waFirstInstEmask(k12);  // Wa_14015360517
    waAccClearBeforeEot(k12); // Wa_14010017096

    ErrorHandler eh;
    {
      SWSBAnalyzer swsb(k12, eh, SWSB_ENCODE_MODE::SWSBInvalidMode, 16);
      swsb.run();
    }
    waEotRegDist1(k12); // Wa_14013672992
    specialArfRegDist1(k12);
    if (!checkAccDstStride(k12)) // Wa_14014617373
      return false;

    {
      // semantic check on the IR; PCs here are the original Gen11 PCs
      ErrorHandler ehc;
      CheckSemantics(k12, ehc,
                     IGA_WARNINGS_REGIONS | IGA_WARNINGS_TYPES |
                         IGA_WARNINGS_SCHED);
      std::unordered_map<PC, const Instruction *> byPc;
      for (Block *b : k12.getBlockList())
        for (Instruction *i : b->getInstList())
          byPc.emplace(i->getPC(), i);
      auto where = [&](const Diagnostic &d) {
        auto it = byPc.find(d.at.offset);
        return it == byPc.end() ? std::string()
                                : " | " + fmt(m12, *it->second);
      };
      for (auto &d : ehc.getWarnings())
        r.warn(d.at.offset, "check: " + d.message + where(d));
      for (auto &d : ehc.getErrors())
        r.error(d.at.offset, "check: " + d.message + where(d));
    }

    EncoderOpts eo(/*autoCompact*/ true, /*compactMissIsWarning*/ true,
                   /*forceNoCompact*/ false);
    eo.autoDepSet = false; // already scheduled above
    void *obits = nullptr;
    size_t olen = 0;
    try {
      ged::Encode(m12, eo, eh, k12, obits, olen);
    } catch (const FatalError &e) {
      r.error(0, std::string("gen12 encode fatal: ") + e.what());
      return false;
    }
    for (auto &d : eh.getWarnings())
      r.warn(d.at.offset, d.message);
    for (auto &d : eh.getErrors())
      r.error(d.at.offset, "gen12 encode: " + d.message);
    if (eh.hasErrors() || !obits)
      return false;
    out.assign((const uint8_t *)obits, (const uint8_t *)obits + olen);
    r.bytesOut = olen;

    // self-check: the Gen12 bits must decode cleanly
    ErrorHandler ehv;
    Kernel *kv = ged::Decode(m12, DecoderOpts(false), ehv, out.data(), olen);
    if (!kv || ehv.hasErrors()) {
      for (auto &d : ehv.getErrors())
        r.error(d.at.offset, "gen12 re-decode: " + d.message);
      delete kv;
      return false;
    }
    r.instsOut = (int)kv->getInstructionCount();
    if (asm12)
      *asm12 = format(m12, *kv, out.data());
    verifyEquivalent(*k11, *kv);
    delete kv;
    return r.errors.empty();
  }

private:
  const Model &m11, &m12;
  int m_simd; // dispatch width if known, else 0
  Report &r;
  std::unordered_map<const Block *, Block *> bmap;
  std::vector<Instruction *> m_before; // emitted ahead of translate()'s result

  static std::string format(const Model &m, const Kernel &k, const void *bits) {
    ErrorHandler eh;
    std::stringstream ss;
    FormatOpts fo(m);
    fo.printInstBits = false;
    FormatKernel(eh, ss, fo, k, bits);
    return ss.str();
  }

  /////////////////////////////////////////////////////////////////////////
  // 2. rebuild for XE
  bool rebuild(Kernel &k11, Kernel &k12) {
    for (Block *b : k11.getBlockList()) {
      Block *nb = k12.createBlock();
      nb->setPC(b->getPC());
      nb->setID(b->getID());
      bmap[b] = nb;
      k12.appendBlock(nb);
    }
    bool ok = true;
    // unreachable code (e.g. a stub IGC appends after the EOT) is dropped;
    // verifyEquivalent recomputes the same set from the Gen11 code
    Lin l11 = linearize(k11);
    std::vector<bool> dead = unreachableInsts(l11);
    std::unordered_set<const Instruction *> deadSet;
    for (size_t x = 0; x < dead.size(); x++)
      if (dead[x])
        deadSet.insert(l11.v[x]);
    int mutDce = getenv("XLAT_TEST_MUTATE_DCE") ? atoi(getenv("XLAT_TEST_MUTATE_DCE")) : -1;
    for (Block *b : k11.getBlockList()) {
      Block *nb = bmap[b];
      const InstList &il = b->getInstList();
      for (auto it = il.begin(); it != il.end(); ++it) {
        if (deadSet.count(*it)) {
          r.deadDropped++;
          continue;
        }
        if (mutDce >= 0 && !(*it)->getOpSpec().isBranching() && mutDce-- == 0)
          continue; // self-test of verifyEquivalent's dead-code rule only
        m_before.clear();
        Instruction *ni = translate(k12, b, it);
        if (!ni) {
          ok = false;
          continue;
        }
        // instructions a lowering emits ahead of the main one share its PC
        for (Instruction *p : m_before) {
          p->setPC((*it)->getPC());
          p->setLoc((*it)->getLoc());
          nb->appendInstruction(p);
        }
        ni->setPC((*it)->getPC());
        ni->setLoc((*it)->getLoc());
        nb->appendInstruction(ni);
      }
    }
    return ok;
  }

  static void copyOpts(const Instruction &from, Instruction &to) {
    // Compacted is recomputed; Switch/NoPreempt/NoDDClr/NoDDChk are
    // Gen11 hardware-scoreboard and scheduling hints with no XE encoding.
    for (InstOpt o : {InstOpt::ACCWREN, InstOpt::ATOMIC, InstOpt::BREAKPOINT,
                      InstOpt::EOT, InstOpt::SERIALIZE})
      if (from.hasInstOpt(o))
        to.addInstOpt(o);
  }

  Block *remap(const Block *b) {
    auto it = bmap.find(b);
    return it == bmap.end() ? nullptr : it->second;
  }

  Instruction *translate(Kernel &k12, Block *b, InstList::const_iterator it) {
    const Instruction &i = **it;
    Op op = i.getOp();
    switch (op) {
    case Op::SEND:
    case Op::SENDC:
    case Op::SENDS:
    case Op::SENDSC:
      return translateSend(k12, b, it);
    case Op::WAIT:
      return translateWait(k12, i);
    case Op::MATH:
      if (i.getMathFc() == MathFC::FDIV)
        return lowerFdiv(k12, i);
      if (i.getMathFc() == MathFC::POW)
        return lowerPow(k12, i);
      break;
    default:
      break;
    }
    const OpSpec &os12 = m12.lookupOpSpec(op);
    if (!os12.isValid()) {
      r.error(i.getPC(), "no Gen12 equivalent: " + fmt(m11, i));
      return nullptr;
    }
    if (os12.isBranching())
      return translateBranch(k12, i, os12);

    Instruction *ni = k12.createBasicInstruction(
        os12, i.getPredication(), i.getFlagReg(), i.getExecSize(),
        i.getChannelOffset(), i.getMaskCtrl(), i.getFlagModifier(),
        i.getSubfunction());
    if (os12.supportsDestination())
      ni->getDestination() = i.getDestination();
    unsigned n = i.getSourceCount();
    for (unsigned s = 0; s < n; s++) {
      const Operand &src = i.getSource(s);
      if (src.getKind() == Operand::Kind::LABEL) {
        Block *t = remap(src.getTargetBlock());
        if (t)
          ni->setLabelSource((SourceIndex)s, t, src.getType());
        else
          ni->setLabelSource((SourceIndex)s, src.getImmediateValue().s32,
                             src.getType());
      } else if (os12.isTernary() && s < 2 &&
                 src.getKind() == Operand::Kind::DIRECT &&
                 ternaryRegionGen12(src.getRegion()).getVt() !=
                     src.getRegion().getVt()) {
        Operand o(src);
        o.setRegion(ternaryRegionGen12(src.getRegion()));
        ni->setSource((SourceIndex)s, o);
      } else {
        ni->setSource((SourceIndex)s, src);
      }
    }
    copyOpts(i, *ni);
    retypeNfAcc(*ni);
    return ni;
  }

  /////////////////////////////////////////////////////////////////////////
  // NF ("native float", accumulator-only, wider than fp32) exists on Gen11
  // only (Mesa: NF valid iff ver == 11; IGA's XE model rejects it). Apple's
  // IGC uses it for plane interpolation:
  //   (W) mad (8) acc0.0:nf  c0  dx  a        acc = c0 + dx*a
  //       mad (8) dst:f  acc0.0:nf  dy  b     dst = acc + dy*b
  // We retype every NF accumulator operand to :f. The instructions stay;
  // Gen12 3-src takes acc0:f as dst and src (Apple's code already uses that)
  // and only the extra internal precision of the intermediate is lost (Mesa
  // computes interpolation in fp32 on Gfx11+ as well).
  // Precondition (checkNfAcc): an NF value is consumed only as NF.
  static bool isAccOpnd(const Operand &o) {
    return o.getKind() == Operand::Kind::DIRECT &&
           o.getDirRegName() == RegName::ARF_ACC;
  }

  void retypeNfAcc(Instruction &ni) {
    int mut = getenv("XLAT_TEST_MUTATE_NF") ? atoi(getenv("XLAT_TEST_MUTATE_NF")) : -1;
    auto fix = [&](Operand &o) {
      if (!isAccOpnd(o) || o.getType() != Type::NF)
        return;
      // self-test of verifyEquivalent's NF rule only: wrong replacement type
      o.setType(mut == r.nfRetyped ? Type::HF : Type::F);
      r.nfRetyped++;
    };
    if (ni.getOpSpec().supportsDestination())
      fix(ni.getDestination());
    for (unsigned s = 0; s < ni.getSourceCount(); s++)
      fix(ni.getSource(s));
  }

  // Per block, in order: an NF read must see an NF write of the same acc
  // register earlier in the block, and nothing else may read an acc register
  // whose last write was NF (an NF value spans two acc registers per 8
  // lanes, so the next register counts as written too). Implicit acc users
  // (AccWrEn, mac/mach, ...) count as non-NF reads and writes of the acc
  // registers their channels map to (channel offset * type size / 32 B).
  bool checkNfAcc(const Kernel &k) {
    bool ok = true;
    for (const Block *b : k.getBlockList()) {
      std::map<int, bool> lastNf; // acc reg -> last write was NF
      for (const Instruction *i : b->getInstList()) {
        bool implicitAcc = i->hasInstOpt(InstOpt::ACCWREN) || i->is(Op::MAC) ||
                           i->is(Op::MACH) || i->is(Op::SADA2) || i->is(Op::MACL);
        auto bad = [&](const char *why) {
          r.error(i->getPC(), std::string("NF accumulator use not handled (") +
                                  why + "): " + fmt(m11, *i));
          ok = false;
        };
        for (unsigned s = 0; s < i->getSourceCount(); s++) {
          const Operand &o = i->getSource(s);
          if (!isAccOpnd(o))
            continue;
          int g = o.getDirRegRef().regNum;
          auto it = lastNf.find(g);
          bool nfWritten = it != lastNf.end() && it->second;
          if (o.getType() == Type::NF && !nfWritten)
            bad("NF read without an NF write before it in the block");
          else if (o.getType() != Type::NF && nfWritten)
            bad("non-NF read of an NF value");
        }
        // implicit accumulator: the registers its channels map to, e.g.
        // "mac (16|M16) :hf" -> acc1 (Apple writes acc1 explicitly first)
        int ts = std::max(1, (int)TypeSizeInBitsWithDefault(
                                 i->getDestination().getType(), 32) / 8);
        int ch = 4 * (int)i->getChannelOffset(); // M0, M4, ... M28
        int accLo = ch * ts / 32, accHi = (ch + (int)i->getExecSize()) * ts - 1;
        accHi /= 32;
        if (implicitAcc)
          for (int g = accLo; g <= accHi; g++)
            if (lastNf.count(g) && lastNf[g])
              bad("implicit accumulator access to an NF value");
        if (i->getOpSpec().supportsDestination() && isAccOpnd(i->getDestination())) {
          int g = i->getDestination().getDirRegRef().regNum;
          bool nf = i->getDestination().getType() == Type::NF;
          lastNf[g] = nf;
          lastNf[g + 1] = nf;
        }
        if (implicitAcc)
          for (int g = accLo; g <= accHi; g++)
            lastNf[g] = false;
      }
    }
    return ok;
  }


  Instruction *translateBranch(Kernel &k12, const Instruction &i,
                               const OpSpec &os12) {
    Instruction *ni = k12.createBranchInstruction(
        os12, i.getPredication(), i.getFlagReg(), i.getExecSize(),
        i.getChannelOffset(), i.getMaskCtrl(), i.getBranchCtrl());
    if (os12.supportsDestination())
      ni->getDestination() = i.getDestination();
    // XE branches: src0 = JIP (label or register), src1 = UIP if binary.
    std::vector<const Operand *> labels, regs;
    for (unsigned s = 0; s < i.getSourceCount(); s++) {
      const Operand &src = i.getSource(s);
      if (src.getKind() == Operand::Kind::LABEL)
        labels.push_back(&src);
      else if (src.getKind() == Operand::Kind::DIRECT &&
               src.getDirRegName() != RegName::ARF_IP &&
               src.getDirRegName() != RegName::ARF_NULL)
        regs.push_back(&src);
    }
    bool unary = (os12.format & OpSpec::Format::UNARY) != 0;
    unsigned want = unary ? 1 : 2;
    unsigned s = 0;
    for (const Operand *reg : regs) {
      if (s < want)
        ni->setSource((SourceIndex)s++, *reg);
    }
    for (const Operand *l : labels) {
      if (s >= want)
        break;
      Block *t = remap(l->getTargetBlock());
      if (t)
        ni->setLabelSource((SourceIndex)s++, t, l->getType());
      else
        ni->setLabelSource((SourceIndex)s++, l->getImmediateValue().s32,
                           l->getType());
    }
    if (s != want) {
      r.error(i.getPC(), "branch operands don't map to Gen12 (" +
                             std::to_string(s) + "/" + std::to_string(want) +
                             "): " + fmt(m11, i));
      return nullptr;
    }
    copyOpts(i, *ni);
    return ni;
  }

  // Gen11 keeps the SFID in ExDesc[3:0] and EOT in ExDesc[5]; XE has a
  // separate SFID field and requires ExDesc[5] = 0 (EOT is an inst option).
  // With a register ExDesc (a0.#) the SFID is only known at run time on
  // Gen11; recover it from the immediate that was written into a0.#.
  Instruction *translateSend(Kernel &k12, Block *b,
                             InstList::const_iterator it) {
    const Instruction &i = **it;
    bool sendc = i.getOp() == Op::SENDC || i.getOp() == Op::SENDSC;
    const OpSpec &os12 = m12.lookupOpSpec(sendc ? Op::SENDC : Op::SEND);
    SendDesc exDesc = i.getExtMsgDescriptor();
    SendDesc desc = i.getMsgDescriptor();
    SFID sfid = i.getSendFc();
    if (exDesc.isImm()) {
      exDesc.imm &= ~0x2Fu; // drop SFID[3:0] and EOT[5]
    } else if (sfid == SFID::A0REG || sfid == SFID::INVALID) {
      uint32_t v;
      if (!findA0Imm(b, it, exDesc.reg, v)) {
        r.error(i.getPC(), "register ExDesc with unknown SFID: " +
                               fmt(m11, i));
        return nullptr;
      }
      sfid = sfidFromEncoding(Platform::GEN11, v & 0xF);
      r.a0ExDescSfids++;
    }
    if (sfid == SFID::INVALID || sfid == SFID::A0REG) {
      r.error(i.getPC(), "unresolved SFID: " + fmt(m11, i));
      return nullptr;
    }
    Instruction *ni = k12.createSendInstruction(
        os12, sfid, i.getPredication(), i.getFlagReg(), i.getExecSize(),
        i.getChannelOffset(), i.getMaskCtrl(), 0, exDesc, desc);
    ni->getDestination() = i.getDestination();
    ni->setSource(SourceIndex::SRC0, i.getSource(SourceIndex::SRC0));
    if (i.getOp() == Op::SENDS || i.getOp() == Op::SENDSC) {
      ni->setSource(SourceIndex::SRC1, i.getSource(SourceIndex::SRC1));
      r.sendsMerged++;
    } else {
      ni->setDirectSource(SourceIndex::SRC1, SrcModifier::NONE,
                          RegName::ARF_NULL, REGREF_ZERO_ZERO,
                          os12.implicitSrcRegion(1, i.getExecSize(), false),
                          os12.implicitSrcType(1, false));
      ni->setSrc1Length(0);
    }
    if (i.getDstLength() >= 0)
      ni->setDstLength(i.getDstLength());
    if (i.getSrc0Length() >= 0)
      ni->setSrc0Length(i.getSrc0Length());
    if (i.getSrc1Length() >= 0)
      ni->setSrc1Length(i.getSrc1Length());
    copyOpts(i, *ni);
    return ni;
  }

  // scan backwards in the block for "mov/or a0.N <- imm"
  bool findA0Imm(Block *b, InstList::const_iterator it, RegRef a0,
                 uint32_t &v) {
    const InstList &il = b->getInstList();
    while (it != il.begin()) {
      --it;
      const Instruction &p = **it;
      const Operand &d = p.getDestination();
      if (!p.getOpSpec().supportsDestination() ||
          d.getKind() != Operand::Kind::DIRECT ||
          d.getDirRegName() != RegName::ARF_A ||
          d.getDirRegRef().subRegNum != a0.subRegNum)
        continue;
      for (unsigned s = 0; s < p.getSourceCount(); s++) {
        const Operand &src = p.getSource(s);
        if (src.getKind() == Operand::Kind::IMMEDIATE) {
          v = src.getImmediateValue().u32;
          return true;
        }
      }
      return false;
    }
    return false;
  }

  // Gen11 "wait n0.0" after a gateway barrier -> XE "sync.bar"
  // (Mesa: BRW_OPCODE_WAIT is emitted as SYNC(TGL_SYNC_BAR) on Gfx12).
  Instruction *translateWait(Kernel &k12, const Instruction &i) {
    const Operand &src = i.getSource(0);
    if (src.getKind() != Operand::Kind::DIRECT ||
        src.getDirRegName() != RegName::ARF_N) {
      r.error(i.getPC(), "wait on something other than n#: " + fmt(m11, i));
      return nullptr;
    }
    Instruction *ni = k12.createBasicInstruction(
        m12.lookupOpSpec(Op::SYNC), Predication(), REGREF_ZERO_ZERO,
        ExecSize::SIMD1, ChannelOffset::M0, MaskCtrl::NOMASK,
        FlagModifier::NONE, SyncFC::BAR);
    ni->setSource(SourceIndex::SRC0, Operand::SRC_REG_NULL_UD);
    r.waitsToSyncBar++;
    return ni;
  }

  /////////////////////////////////////////////////////////////////////////
  // GRF usage: which registers the kernel ever touches. A register no
  // operand or send payload covers can serve as a scratch temporary.
  // Indirect GRF access makes every register potentially live.
  static const int NUM_GRF = 128;
  bool m_grfUsed[NUM_GRF] = {};
  bool m_grfUnknown = false; // indirect access or unknown payload size
  const char *m_unknownWhy = "";
  int m_grfTaken = 0;        // scratch registers handed out so far

  void markBytes(int reg, int byteOff, int span) {
    if (reg < 0 || span <= 0)
      return;
    int first = reg + byteOff / 32;
    int last = reg + (byteOff + span - 1) / 32;
    for (int g = first; g <= last && g < NUM_GRF; g++)
      m_grfUsed[g] = true;
  }

  void markRegs(const Operand &o, int nregs) {
    if (o.getKind() != Operand::Kind::DIRECT ||
        o.getDirRegName() != RegName::GRF_R)
      return;
    if (nregs < 0) {
      m_unknownWhy = "send payload of unknown length";
      m_grfUnknown = true;
      return;
    }
    markBytes(o.getDirRegRef().regNum, 0, std::max(nregs, 1) * 32);
  }

  void markOperand(const Operand &o, int execSize, bool isDst) {
    if (o.getKind() == Operand::Kind::INDIRECT) {
      m_indirectOffs.push_back(o.getIndImmAddr());
      return;
    }
    if ((o.getKind() != Operand::Kind::DIRECT &&
         o.getKind() != Operand::Kind::MACRO) ||
        o.getDirRegName() != RegName::GRF_R)
      return;
    int ts = std::max(1, (int)TypeSizeInBitsWithDefault(o.getType(), 32) / 8);
    Region rg = o.getRegion();
    int h = rg.getHz() == Region::Horz::HZ_INVALID ? 1 : (int)rg.getHz();
    int span;
    if (isDst) {
      span = ((execSize - 1) * std::max(h, 1) + 1) * ts;
    } else if (rg.getVt() != Region::Vert::VT_INVALID &&
               rg.getWi() != Region::Width::WI_INVALID &&
               (int)rg.getWi() > 0) {
      int v = (int)rg.getVt(), w = (int)rg.getWi();
      int rows = std::max(1, execSize / w);
      span = ((rows - 1) * v + (w - 1) * h + 1) * ts;
    } else { // ternary align1 regions; be generous
      int v = rg.getVt() == Region::Vert::VT_INVALID ? 0 : (int)rg.getVt();
      int s = std::max(v, h);
      span = s == 0 ? ts : execSize * s * ts;
    }
    markBytes(o.getDirRegRef().regNum, o.getDirRegRef().subRegNum * ts, span);
  }

  void scanGrfUse(const Kernel &k) {
    for (const Block *b : k.getBlockList())
      for (const Instruction *i : b->getInstList()) {
        int es = (int)i->getExecSize();
        if (i->getOpSpec().isAnySendFormat()) {
          markRegs(i->getDestination(), i->getDstLength());
          markRegs(i->getSource(0), i->getSrc0Length());
          if (i->getSourceCount() > 1)
            markRegs(i->getSource(1), i->getSrc1Length());
          continue;
        }
        if (i->getOpSpec().supportsDestination()) {
          markOperand(i->getDestination(), es, true);
          noteA0Write(*i);
        }
        for (unsigned s = 0; s < i->getSourceCount(); s++)
          markOperand(i->getSource(s), es, false);
      }
    markIndirectWindows();
    if (getenv("XLAT_DUMP_GRF")) {
      int nfree = 0;
      for (int g = 0; g < NUM_GRF; g++)
        nfree += !m_grfUsed[g];
      printf("GRF free=%d unknown=%d why=%s a0bases=%zu indirect=%zu\n", nfree,
             (int)m_grfUnknown, m_unknownWhy, m_a0Bases.size(),
             m_indirectOffs.size());
    }
    // r0 (thread payload header) and r127 (EOT payload by convention) are
    // never handed out even if this kernel happens not to name them.
    m_grfUsed[0] = m_grfUsed[NUM_GRF - 1] = true;
  }

  // Indirect GRF access (r[a0.#, off]). Apple's IGC emits it in the
  // per-lane shuffle form "add a0.0 <- (lane byte offsets) + base" or
  // "mov a0.0 <- base", where base is the byte address of the register
  // being indexed and lanes stay inside it (IGC sanitizes the offsets).
  // Assumption: every access lies in [base+off, base+off+INDIRECT_WINDOW).
  // That is twice the widest window IGC's pattern produces. Any other way
  // of writing a0 makes the whole register file unknown.
  static const int INDIRECT_WINDOW = 4 * 32;
  std::vector<int> m_a0Bases;
  std::vector<int> m_indirectOffs;
  bool m_a0Opaque = false;

  void noteA0Write(const Instruction &i) {
    const Operand &d = i.getDestination();
    if (d.getKind() != Operand::Kind::DIRECT ||
        d.getDirRegName() != RegName::ARF_A)
      return;
    bool imm = false;
    for (unsigned s = 0; s < i.getSourceCount(); s++) {
      const Operand &o = i.getSource(s);
      if (o.getKind() == Operand::Kind::IMMEDIATE) {
        m_a0Bases.push_back((int)o.getImmediateValue().u32);
        imm = true;
      }
    }
    if (!imm || !(i.is(Op::MOV) || i.is(Op::ADD)))
      m_a0Opaque = true;
  }

  void markIndirectWindows() {
    if (m_indirectOffs.empty())
      return; // a0 only feeds send descriptors
    if (m_a0Opaque || m_a0Bases.empty()) {
      m_unknownWhy = m_a0Opaque ? "a0 written by a non-imm mov/add"
                                : "indirect access with no a0 base";
      m_grfUnknown = true;
      return;
    }
    for (int base : m_a0Bases)
      for (int off : m_indirectOffs) {
        int byte = base + off;
        if (byte < 0 || byte >= NUM_GRF * 32) {
          m_unknownWhy = "a0 base outside the GRF file";
          m_grfUnknown = true; // not a GRF address; don't guess
          return;
        }
        markBytes(0, byte, INDIRECT_WINDOW);
        for (int g = byte / 32; g <= (byte + INDIRECT_WINDOW - 1) / 32; g++)
          if (g < NUM_GRF)
            m_indirectGrfs.insert(g);
      }
    r.indirectBounded = true;
  }
  std::set<int> m_indirectGrfs; // GRFs any indirect access may read

  // Scratch for short-lived temporaries (value dead after the next
  // instruction): a few 2-GRF blocks taken once and used in rotation, so
  // consecutive lowerings can overlap; SWSB orders reuse of a block.
  static const int SCRATCH_BLOCKS = 4;
  std::vector<int> m_scratch;
  int m_scratchNext = 0;

  int scratch2() {
    if (m_scratch.empty()) {
      for (int k = 0; k < SCRATCH_BLOCKS; k++) {
        int g = takeFreeGrfs(2);
        if (g < 0)
          break;
        m_scratch.push_back(g);
      }
      if (m_scratch.empty())
        return -1;
    }
    int g = m_scratch[m_scratchNext];
    m_scratchNext = (m_scratchNext + 1) % (int)m_scratch.size();
    return g;
  }

  // n consecutive free GRFs, even-aligned when n > 1; -1 if none
  int takeFreeGrfs(int n) {
    if (m_grfUnknown)
      return -1;
    int step = n > 1 ? 2 : 1;
    for (int g = 2; g + n <= NUM_GRF - 1; g += step) {
      bool ok = true;
      for (int j = 0; j < n && ok; j++)
        ok = !m_grfUsed[g + j];
      if (ok) {
        for (int j = 0; j < n; j++)
          m_grfUsed[g + j] = true;
        m_grfTaken += n;
        return g;
      }
    }
    return -1;
  }

  static bool sameGrfRange(const Operand &a, const Operand &b) {
    return a.getKind() == Operand::Kind::DIRECT &&
           b.getKind() == Operand::Kind::DIRECT &&
           a.getDirRegName() == b.getDirRegName() &&
           a.getDirRegRef().regNum == b.getDirRegRef().regNum &&
           a.getDirRegRef().subRegNum == b.getDirRegRef().subRegNum &&
           a.getType() == b.getType();
  }

  // GRF numbers [first, first+count) covered by a packed operand of
  // execSize elements; scalars cover one element
  static void grfRange(const Operand &o, int execSize, int &first,
                       int &count) {
    int ts = std::max(1, (int)TypeSizeInBitsWithDefault(o.getType(), 32) / 8);
    Region rg = o.getRegion();
    bool scalar = rg.getVt() == Region::Vert::VT_0 &&
                  rg.getHz() == Region::Horz::HZ_0;
    int stride = rg.getHz() == Region::Horz::HZ_INVALID ||
                         rg.getHz() == Region::Horz::HZ_0
                     ? 1
                     : (int)rg.getHz();
    int bytes = scalar ? ts : execSize * stride * ts;
    int off = o.getDirRegRef().subRegNum * ts;
    first = o.getDirRegRef().regNum;
    count = (off + bytes + 31) / 32;
  }

  static bool overlaps(const Operand &a, const Operand &b, int execSize) {
    if (a.getKind() != Operand::Kind::DIRECT ||
        b.getKind() != Operand::Kind::DIRECT ||
        a.getDirRegName() != RegName::GRF_R ||
        b.getDirRegName() != RegName::GRF_R)
      return a.getKind() == Operand::Kind::INDIRECT ||
             b.getKind() == Operand::Kind::INDIRECT;
    int fa, na, fb, nb;
    grfRange(a, execSize, fa, na);
    grfRange(b, execSize, fb, nb);
    return fa < fb + nb && fb < fa + na;
  }

  // Gen12 has no math.fdiv (GED: FDIV is valid on gen7..gen11 only).
  //   math.fdiv d, a, b  ->  math.inv t, b ; mul d, a, t
  // t = d when that cannot clobber a (or a differently placed b);
  // otherwise t comes from GRFs this kernel never touches.
  // Precision: inv+mul is what Mesa emits for fdiv on all Gfx versions;
  // it is within Metal's fast-math bound for division.
  Instruction *lowerFdiv(Kernel &k12, const Instruction &i) {
    const Operand &d = i.getDestination(), &a = i.getSource(0),
                  &b = i.getSource(1);
    int es = (int)i.getExecSize();
    Type t = d.getType();
    if (d.getKind() != Operand::Kind::DIRECT ||
        d.getDirRegName() != RegName::GRF_R || a.getType() != t ||
        b.getType() != t || (t != Type::F && t != Type::HF)) {
      r.error(i.getPC(), "fdiv form not handled: " + fmt(m11, i));
      return nullptr;
    }
    // the dst region itself can hold 1/b when it is packed (any subregister:
    // e.g. "(8|M8) r10.8:hf") and does not overlap a, which mul reads later
    bool dstPacked = d.getRegion().getHz() == Region::Horz::HZ_1;
    bool inPlace = dstPacked && !overlaps(d, a, es) &&
                   (!overlaps(d, b, es) || sameGrfRange(d, b));
    RegRef tmp = d.getDirRegRef();
    if (!inPlace) {
      int g = scratch2(); // fdiv covers at most 2 GRFs (SIMD16 :f)
      int ts = std::max(1, (int)TypeSizeInBitsWithDefault(t, 32) / 8);
      if (g >= 0) {
        tmp = RegRef((uint16_t)g, (uint16_t)0);
      } else {
        int at = deadTemp(i, es * ts, &a); // inv must not clobber a
        if (at < 0) {
          r.error(i.getPC(), "fdiv needs a temporary but no register is dead "
                             "here: " + fmt(m11, i));
          return nullptr;
        }
        tmp = RegRef((uint16_t)(at / 32), (uint16_t)((at % 32) / ts));
        r.liveTemps++;
      }
    }
    Region tsrc = es >= 8 ? Region::SRC881
                  : es == 4 ? Region::SRC441
                  : es == 2 ? Region::SRC221
                            : Region::SRC010;

    const OpSpec &math = m12.lookupOpSpec(Op::MATH);
    Instruction *inv = k12.createBasicInstruction(
        math, i.getPredication(), i.getFlagReg(), i.getExecSize(),
        i.getChannelOffset(), i.getMaskCtrl(), FlagModifier::NONE,
        MathFC::INV);
    inv->setDirectDestination(DstModifier::NONE, RegName::GRF_R, tmp,
                              Region::Horz::HZ_1, t);
    inv->setSource(SourceIndex::SRC0, b);
    m_before.push_back(inv);

    Instruction *mul = k12.createBasicInstruction(
        m12.lookupOpSpec(Op::MUL), i.getPredication(), i.getFlagReg(),
        i.getExecSize(), i.getChannelOffset(), i.getMaskCtrl(),
        i.getFlagModifier(), InvalidFC::INVALID);
    mul->getDestination() = d; // keeps .sat
    mul->setSource(SourceIndex::SRC0, a);
    mul->setDirectSource(SourceIndex::SRC1, SrcModifier::NONE, RegName::GRF_R,
                         tmp, tsrc, t);
    copyOpts(i, *mul);
    r.fdivLowered++;
    if (!inPlace)
      r.fdivScratch++;
    return mul;
  }

  // Gen12 has no math.pow either (GED's TGL model accepts math FC 1-7 and
  // 11-15 only; Mesa sets lower_fpow for Gfx12+ and emits exp2(log2(x)*y)).
  //   math.pow d, a, b -> math.log t, a ; mul t, t, b ; math.exp d, t
  // (log/exp are base 2). t = d unless d overlaps b, which the mul reads
  // after the log wrote t; then t comes from unused GRFs. Edge cases follow
  // Mesa's lowering (x < 0 -> NaN; pow(0, 0) -> NaN instead of 1).
  Instruction *lowerPow(Kernel &k12, const Instruction &i) {
    const Operand &d = i.getDestination(), &a = i.getSource(0),
                  &b = i.getSource(1);
    int es = (int)i.getExecSize();
    Type t = d.getType();
    if (d.getKind() != Operand::Kind::DIRECT ||
        d.getDirRegName() != RegName::GRF_R || a.getType() != t ||
        b.getType() != t || t != Type::F ||
        i.getFlagModifier() != FlagModifier::NONE) {
      r.error(i.getPC(), "pow form not handled: " + fmt(m11, i));
      return nullptr;
    }
    bool dstPacked = d.getRegion().getHz() == Region::Horz::HZ_1;
    bool inPlace = dstPacked && !overlaps(d, b, es);
    RegRef tmp = d.getDirRegRef();
    if (!inPlace) {
      int g = scratch2(); // at most 2 GRFs (SIMD16 :f)
      if (g >= 0) {
        tmp = RegRef((uint16_t)g, (uint16_t)0);
      } else {
        int at = deadTemp(i, es * 4, &b); // mul reads b after log wrote t
        if (at < 0) {
          r.error(i.getPC(), "pow needs a temporary but no register is dead "
                             "here: " + fmt(m11, i));
          return nullptr;
        }
        tmp = RegRef((uint16_t)(at / 32), (uint16_t)((at % 32) / 4));
        r.liveTemps++;
      }
    }
    Region tsrc = es >= 8 ? Region::SRC881
                  : es == 4 ? Region::SRC441
                  : es == 2 ? Region::SRC221
                            : Region::SRC010;
    const OpSpec &math = m12.lookupOpSpec(Op::MATH);
    Instruction *lg = k12.createBasicInstruction(
        math, i.getPredication(), i.getFlagReg(), i.getExecSize(),
        i.getChannelOffset(), i.getMaskCtrl(), FlagModifier::NONE,
        MathFC::LOG);
    lg->setDirectDestination(DstModifier::NONE, RegName::GRF_R, tmp,
                             Region::Horz::HZ_1, t);
    lg->setSource(SourceIndex::SRC0, a);
    m_before.push_back(lg);

    Instruction *mul = k12.createBasicInstruction(
        m12.lookupOpSpec(Op::MUL), i.getPredication(), i.getFlagReg(),
        i.getExecSize(), i.getChannelOffset(), i.getMaskCtrl(),
        FlagModifier::NONE, InvalidFC::INVALID);
    mul->setDirectDestination(DstModifier::NONE, RegName::GRF_R, tmp,
                              Region::Horz::HZ_1, t);
    RegRef mtmp = tmp; // self-test of the pow verifier rule only
    if (getenv("XLAT_TEST_MUTATE_POW") &&
        atoi(getenv("XLAT_TEST_MUTATE_POW")) == r.powLowered)
      mtmp.regNum = (uint16_t)(tmp.regNum + 2);
    mul->setDirectSource(SourceIndex::SRC0, SrcModifier::NONE, RegName::GRF_R,
                         mtmp, tsrc, t);
    mul->setSource(SourceIndex::SRC1, b);
    m_before.push_back(mul);

    Instruction *ex = k12.createBasicInstruction(
        math, i.getPredication(), i.getFlagReg(), i.getExecSize(),
        i.getChannelOffset(), i.getMaskCtrl(), FlagModifier::NONE,
        MathFC::EXP);
    ex->getDestination() = d; // keeps .sat
    ex->setDirectSource(SourceIndex::SRC0, SrcModifier::NONE, RegName::GRF_R,
                        tmp, tsrc, t);
    copyOpts(i, *ex);
    r.powLowered++;
    if (!inPlace)
      r.powScratch++;
    return ex;
  }

  /////////////////////////////////////////////////////////////////////////
  // 3. workarounds before scoreboarding

  Instruction *firstInst(Kernel &k, Block **blk) {
    for (Block *b : k.getBlockList())
      if (!b->getInstList().empty()) {
        *blk = b;
        return b->getInstList().front();
      }
    return nullptr;
  }

  // Wa_14015360517: the first instruction must have a non-zero emask.
  // Mesa skips this when the first instruction is NoMask or spans the
  // whole dispatch width; without a known width we only trust NoMask.
  void waFirstInstEmask(Kernel &k) {
    Block *b = nullptr;
    Instruction *f = firstInst(k, &b);
    if (!f || f->getMaskCtrl() == MaskCtrl::NOMASK)
      return;
    if (m_simd && (int)f->getExecSize() == m_simd)
      return;
    Instruction *mov = k.createBasicInstruction(
        m12.lookupOpSpec(Op::MOV), Predication(), REGREF_ZERO_ZERO,
        ExecSize::SIMD8, ChannelOffset::M0, MaskCtrl::NOMASK,
        FlagModifier::NONE, InvalidFC::INVALID);
    mov->setDirectDestination(DstModifier::NONE, RegName::ARF_NULL,
                              REGREF_ZERO_ZERO, Region::Horz::HZ_1, Type::UD);
    ImmVal zero;
    zero = (uint32_t)0;
    mov->setImmediateSource(SourceIndex::SRC0, zero, Type::UD);
    b->insertInstBefore(b->getInstList().begin(), mov);
    r.waFirstInst++;
  }

  static bool usesAcc(const Instruction &i) {
    if (i.hasInstOpt(InstOpt::ACCWREN))
      return true;
    switch (i.getOp()) {
    case Op::MAC:
    case Op::MACH:
    case Op::ADDC:
    case Op::SUBB:
      return true;
    default:
      break;
    }
    auto isAcc = [](const Operand &o) {
      return (o.getKind() == Operand::Kind::DIRECT ||
              o.getKind() == Operand::Kind::MACRO) &&
             o.getDirRegName() == RegName::ARF_ACC;
    };
    if (i.getOpSpec().supportsDestination() && isAcc(i.getDestination()))
      return true;
    for (unsigned s = 0; s < i.getSourceCount(); s++)
      if (isAcc(i.getSource(s)))
        return true;
    return false;
  }

  // Wa_14010017096: clear the accumulator before EOT if it was used.
  void waAccClearBeforeEot(Kernel &k) {
    bool used = false;
    for (Block *b : k.getBlockList()) {
      InstList &il = b->getInstList();
      for (auto it = il.begin(); it != il.end(); ++it) {
        Instruction *i = *it;
        if (i->hasInstOpt(InstOpt::EOT)) {
          if (!used)
            continue;
          Instruction *mov = k.createBasicInstruction(
              m12.lookupOpSpec(Op::MOV), Predication(), REGREF_ZERO_ZERO,
              ExecSize::SIMD16, ChannelOffset::M0, MaskCtrl::NOMASK,
              FlagModifier::NONE, InvalidFC::INVALID);
          mov->setDirectDestination(DstModifier::NONE, RegName::ARF_ACC,
                                    REGREF_ZERO_ZERO, Region::Horz::HZ_1,
                                    Type::F);
          ImmVal zero;
          zero = 0.0f;
          mov->setImmediateSource(SourceIndex::SRC0, zero, Type::F);
          b->insertInstBefore(it, mov);
          r.waAccClear++;
        } else if (usesAcc(*i)) {
          used = true;
        }
      }
    }
  }

  // Divergence depth per instruction (linear order): how many divergent
  // constructs enclose it. Regions: [if, UIP), [goto, UIP) and
  // [while target, while]. jmpi is a uniform jump and opens no region.
  struct CfDepth {
    std::vector<Instruction *> lin;
    std::vector<int> depth;
    std::vector<std::pair<int, int>> regions; // divergent [lo, hi)
    std::vector<bool> resume; // branch target or right after a branch
  };
  static CfDepth divergenceDepth(Kernel &k) {
    CfDepth c;
    std::unordered_map<const Block *, int> start;
    for (Block *b : k.getBlockList()) {
      start[b] = (int)c.lin.size();
      for (Instruction *i : b->getInstList())
        c.lin.push_back(i);
    }
    std::vector<int> delta(c.lin.size() + 1, 0);
    auto target = [&](const Instruction *i, int s) -> int {
      if ((int)i->getSourceCount() <= s)
        return -1;
      const Operand &o = i->getSource(s);
      if (o.getKind() != Operand::Kind::LABEL || !o.getTargetBlock())
        return -1;
      auto it = start.find(o.getTargetBlock());
      return it == start.end() ? -1 : it->second;
    };
    for (int ix = 0; ix < (int)c.lin.size(); ix++) {
      const Instruction *i = c.lin[ix];
      int lo = -1, hi = -1;
      if (i->is(Op::IF) || i->is(Op::GOTO)) {
        lo = ix + 1;
        hi = target(i, 1); // UIP
        if (i->is(Op::GOTO) && hi >= 0 && hi <= ix) { // backward goto: a loop
          lo = hi;
          hi = ix + 1;
        }
      } else if (i->is(Op::WHILE)) {
        lo = target(i, 0);
        hi = ix + 1;
      }
      if (lo >= 0 && hi > lo) {
        delta[lo]++;
        delta[hi]--;
        c.regions.push_back({lo, hi});
      }
    }
    c.depth.assign(c.lin.size(), 0);
    int d = 0;
    for (size_t ix = 0; ix < c.lin.size(); ix++)
      c.depth[ix] = (d += delta[ix]);
    c.resume.assign(c.lin.size() + 1, false);
    for (auto &kv : start)
      c.resume[kv.second] = true;
    for (size_t ix = 0; ix < c.lin.size(); ix++)
      if (c.lin[ix]->getOpSpec().isBranching())
        c.resume[ix + 1] = true;
    return c;
  }

  // dispatch width: --simd if given, else the widest channel range any
  // masked instruction covers
  int dispatchWidth(Kernel &k) { return cfWidth(k); }

  // widest channel range any masked instruction covers
  static int coverageWidth(Kernel &k) {
    int w = 8;
    for (Block *b : k.getBlockList())
      for (Instruction *i : b->getInstList())
        if (i->getMaskCtrl() != MaskCtrl::NOMASK)
          w = std::max(w, 4 * (int)i->getChannelOffset() +
                              (int)i->getExecSize());
    return w > 16 ? 32 : w > 8 ? 16 : 8;
  }

  /////////////////////////////////////////////////////////////////////////
  // Flag bits. The flag file is 64 bits: f0 = bits 0..31, f1 = 32..63.
  // Predicates and conditional modifiers address bit (base + channel), where
  // base is the named subregister and the channel includes the channel
  // offset: "cmp (16|M16) (eq)f0.0" writes bits 16..31, i.e. f0.1.
  // Liveness works on 16-bit subregisters: bit k of a "sub mask" is
  // f(k/2).(k%2), so f0.0=1, f0.1=2, f1.0=4, f1.1=8.
  static uint64_t bitRange(int lo, int n) {
    if (lo < 0) {
      n += lo;
      lo = 0;
    }
    if (n <= 0 || lo >= 64)
      return 0;
    if (lo + n > 64)
      n = 64 - lo;
    return (n >= 64 ? ~0ull : ((1ull << n) - 1)) << lo;
  }
  static unsigned subAny(uint64_t bits) {
    unsigned m = 0;
    for (int k = 0; k < 4; k++)
      if ((bits >> (16 * k)) & 0xFFFF)
        m |= 1u << k;
    return m;
  }
  static unsigned subFull(uint64_t bits) {
    unsigned m = 0;
    for (int k = 0; k < 4; k++)
      if (((bits >> (16 * k)) & 0xFFFF) == 0xFFFF)
        m |= 1u << k;
    return m;
  }
  static int chStart(const Instruction &i) {
    return 4 * (int)i.getChannelOffset();
  }
  static int predBase(const Instruction &i) {
    const RegRef &f = i.getFlagReg();
    return 32 * (f.regNum & 1) + 16 * (f.subRegNum & 1);
  }
  static bool isFlagOpnd(const Operand &o) {
    return (o.getKind() == Operand::Kind::DIRECT ||
            o.getKind() == Operand::Kind::MACRO) &&
           o.getDirRegName() == RegName::ARF_F;
  }
  // bits an explicit flag operand covers (subRegNum is in units of its type)
  static uint64_t flagOpndBits(const Operand &o, int execSize, bool isDst) {
    int tb = (int)TypeSizeInBitsWithDefault(o.getType(), 16);
    int base = 32 * (o.getDirRegRef().regNum & 1) +
               o.getDirRegRef().subRegNum * tb;
    int n = execSize;
    if (!isDst && o.getRegion().getVt() == Region::Vert::VT_0 &&
        (o.getRegion().getHz() == Region::Horz::HZ_0 ||
         o.getRegion().getWi() == Region::Width::WI_1))
      n = 1; // scalar source
    int h = 1;
    Region::Horz hz = o.getRegion().getHz();
    if (hz != Region::Horz::HZ_INVALID && hz != Region::Horz::HZ_0)
      h = (int)hz;
    return bitRange(base, ((n - 1) * h + 1) * tb);
  }
  static uint64_t predReadBits(const Instruction &i) {
    int base = predBase(i), ch = chStart(i), es = (int)i.getExecSize();
    int grp = 1;
    switch (i.getPredication().function) {
    case PredCtrl::SEQ: grp = 1; break;
    case PredCtrl::ANY2H: case PredCtrl::ALL2H: grp = 2; break;
    case PredCtrl::ANY4H: case PredCtrl::ALL4H: grp = 4; break;
    case PredCtrl::ANY8H: case PredCtrl::ALL8H: grp = 8; break;
    case PredCtrl::ANY16H: case PredCtrl::ALL16H: grp = 16; break;
    case PredCtrl::ANY32H: case PredCtrl::ALL32H: grp = 32; break;
    default: return ~0ull; // anyv/allv read across flags
    }
    int lo = (ch / grp) * grp, hi = ((ch + es + grp - 1) / grp) * grp;
    return bitRange(base + lo, hi - lo);
  }
  // sel's conditional modifier selects (min/max); it does not write a flag
  static bool writesCondFlag(const Instruction &i) {
    return i.hasFlagModifier() && !i.is(Op::SEL);
  }
  // every flag bit the instruction reads or writes
  static uint64_t flagTouchBits(const Instruction &i) {
    uint64_t b = 0;
    if (i.hasPredication())
      b |= predReadBits(i);
    if (writesCondFlag(i))
      b |= bitRange(predBase(i) + chStart(i), (int)i.getExecSize());
    int es = (int)i.getExecSize();
    if (i.getOpSpec().supportsDestination() && isFlagOpnd(i.getDestination()))
      b |= flagOpndBits(i.getDestination(), es, true);
    for (unsigned s = 0; s < i.getSourceCount(); s++)
      if (isFlagOpnd(i.getSource(s)))
        b |= flagOpndBits(i.getSource(s), es, false);
    return b;
  }
  // Standard liveness semantics (what Apple's compiler assumed): an
  // unpredicated write kills the subregisters it fully covers, masked or
  // not; predicated or partial writes keep the old bits (count as reads).
  static void flagUseDef(const Instruction &i, unsigned &use, unsigned &def) {
    use = def = 0;
    int es = (int)i.getExecSize();
    if (i.hasPredication())
      use |= subAny(predReadBits(i));
    for (unsigned s = 0; s < i.getSourceCount(); s++)
      if (isFlagOpnd(i.getSource(s)))
        use |= subAny(flagOpndBits(i.getSource(s), es, false));
    auto write = [&](uint64_t bits) {
      if (i.hasPredication()) {
        use |= subAny(bits);
      } else {
        def |= subFull(bits);
        use |= subAny(bits) & ~subFull(bits);
      }
    };
    if (writesCondFlag(i))
      write(bitRange(predBase(i) + chStart(i), es));
    if (i.getOpSpec().supportsDestination() && isFlagOpnd(i.getDestination()))
      write(flagOpndBits(i.getDestination(), es, true));
  }

  struct FlagLive {
    std::vector<unsigned> in;
    unsigned atCf = 0; // live after any branch or at any block start
  };

  // Successors: the next instruction (unless EOT) plus every label target,
  // a superset of real control flow, so liveness errs towards "live".
  FlagLive flagLiveness(Kernel &k, const CfDepth &c) {
    size_t n = c.lin.size();
    std::unordered_map<const Instruction *, size_t> ixOf;
    for (size_t ix = 0; ix < n; ix++)
      ixOf[c.lin[ix]] = ix;
    std::unordered_map<const Block *, size_t> blockStart;
    std::vector<bool> isStart(n, false);
    for (const Block *b : k.getBlockList())
      if (!b->getInstList().empty()) {
        size_t ix = ixOf[b->getInstList().front()];
        blockStart[b] = ix;
        isStart[ix] = true;
      }
    std::vector<unsigned> use(n), def(n);
    std::vector<std::vector<size_t>> succ(n);
    for (size_t ix = 0; ix < n; ix++) {
      const Instruction *i = c.lin[ix];
      flagUseDef(*i, use[ix], def[ix]);
      if (ix + 1 < n && !i->hasInstOpt(InstOpt::EOT))
        succ[ix].push_back(ix + 1);
      for (unsigned s = 0; s < i->getSourceCount(); s++) {
        const Operand &o = i->getSource(s);
        if (o.getKind() != Operand::Kind::LABEL || !o.getTargetBlock())
          continue;
        auto it = blockStart.find(o.getTargetBlock());
        if (it != blockStart.end())
          succ[ix].push_back(it->second);
      }
    }
    FlagLive L;
    L.in.assign(n, 0);
    std::vector<unsigned> out(n, 0);
    for (bool changed = true; changed;) {
      changed = false;
      for (size_t k2 = n; k2-- > 0;) {
        unsigned o = 0;
        for (size_t sx : succ[k2])
          o |= L.in[sx];
        out[k2] = o;
        unsigned in = use[k2] | (o & ~def[k2]);
        if (in != L.in[k2]) {
          L.in[k2] = in;
          changed = true;
        }
      }
    }
    for (size_t ix = 0; ix < n; ix++) {
      if (c.lin[ix]->getOpSpec().isBranching())
        L.atCf |= out[ix];
      if (isStart[ix])
        L.atCf |= L.in[ix];
    }
    return L;
  }

  /////////////////////////////////////////////////////////////////////////
  // GRF liveness at dword granularity, for picking temporaries in kernels
  // that use every register at some point. Same CFG as flagLiveness.
  // Uses are over-approximated (unknown footprint = every dword) and only
  // exact, unpredicated, full-dword writes kill.
  static const int NUM_DW = NUM_GRF * 8;
  typedef std::bitset<NUM_DW> DwSet;

  struct GrfFoot {
    DwSet use, def, touch; // touch: any read or write, incl. partial
  };

  // marks the bytes of a direct GRF operand; false if the shape is unknown
  static bool operandBytes(const Operand &o, int es, bool isDst,
                           std::bitset<NUM_DW * 4> &bytes) {
    if (o.getKind() != Operand::Kind::DIRECT &&
        o.getKind() != Operand::Kind::MACRO)
      return false;
    int ts = std::max(1, (int)TypeSizeInBitsWithDefault(o.getType(), 32) / 8);
    int base = o.getDirRegRef().regNum * 32 + o.getDirRegRef().subRegNum * ts;
    Region rg = o.getRegion();
    auto num = [](int v) { return v; };
    int h = (rg.getHz() == Region::Horz::HZ_INVALID) ? -1 : num((int)rg.getHz());
    int v = (rg.getVt() == Region::Vert::VT_INVALID) ? -1 : num((int)rg.getVt());
    int w = (rg.getWi() == Region::Width::WI_INVALID) ? -1 : num((int)rg.getWi());
    for (int i = 0; i < es; i++) {
      int el;
      if (isDst) {
        el = i * std::max(h, 1);
      } else if (v >= 0 && w > 0 && h >= 0) { // <v;w,h>
        el = (i / w) * v + (i % w) * h;
      } else if (v >= 0 && h >= 0) { // ternary <v;h>: rows of v/h elements
        if (v == 0 && h == 0)
          el = 0;
        else if (h > 0 && v > 0 && v % h == 0)
          el = (i / (v / h)) * v + (i % (v / h)) * h;
        else
          el = i * std::max(v, h);
      } else if (h >= 0) { // ternary src2 <h>
        el = i * h;
      } else {
        return false;
      }
      for (int b = 0; b < ts; b++) {
        int byte = base + el * ts + b;
        if (byte < 0 || byte >= NUM_DW * 4)
          return false;
        bytes.set(byte);
      }
    }
    return true;
  }

  static void bytesToDw(const std::bitset<NUM_DW * 4> &bytes, DwSet *any,
                        DwSet *full) {
    for (int d = 0; d < NUM_DW; d++) {
      int c = bytes[4 * d] + bytes[4 * d + 1] + bytes[4 * d + 2] +
              bytes[4 * d + 3];
      if (c && any)
        any->set(d);
      if (c == 4 && full)
        full->set(d);
    }
  }

  static void markGrfs(int reg, int n, DwSet &s) {
    for (int g = reg; g < reg + n && g < NUM_GRF; g++)
      for (int d = 0; d < 8; d++)
        s.set(g * 8 + d);
  }

  // indirect: GRFs indirect reads may touch (bounded by scanGrfUse), or
  // null/empty when unknown, which makes an indirect read use everything
  static GrfFoot grfFoot(const Instruction &i, const std::set<int> *indirect) {
    GrfFoot f;
    int es = (int)i.getExecSize();
    auto readOp = [&](const Operand &o, int len) {
      if (o.getKind() == Operand::Kind::INDIRECT) {
        if (indirect && !indirect->empty())
          for (int g : *indirect)
            markGrfs(g, 1, f.use);
        else
          f.use.set();
        return;
      }
      if (o.getKind() != Operand::Kind::DIRECT &&
          o.getKind() != Operand::Kind::MACRO)
        return;
      if (o.getDirRegName() != RegName::GRF_R)
        return;
      if (len >= 0) { // send payload: whole registers
        markGrfs(o.getDirRegRef().regNum, std::max(len, 1), f.use);
        return;
      }
      std::bitset<NUM_DW * 4> by;
      if (!operandBytes(o, es, false, by)) {
        f.use.set();
        return;
      }
      bytesToDw(by, &f.use, nullptr);
    };
    auto writeOp = [&](const Operand &o, int len) {
      if (o.getKind() == Operand::Kind::INDIRECT) {
        f.touch.set(); // writes somewhere unknown
        return;
      }
      if (o.getKind() != Operand::Kind::DIRECT &&
          o.getKind() != Operand::Kind::MACRO)
        return;
      if (o.getDirRegName() != RegName::GRF_R)
        return;
      DwSet any, full;
      if (len >= 0) {
        markGrfs(o.getDirRegRef().regNum, std::max(len, 0), any);
        full = any;
      } else {
        std::bitset<NUM_DW * 4> by;
        if (!operandBytes(o, es, true, by)) {
          f.touch.set();
          f.use.set();
          return;
        }
        bytesToDw(by, &any, &full);
      }
      f.touch |= any;
      if (i.hasPredication()) {
        f.use |= any; // old value survives in some channels
      } else {
        f.def |= full;
        f.use |= any & ~full;
      }
    };
    const OpSpec &os = i.getOpSpec();
    if (os.isAnySendFormat()) {
      int dl = i.getDstLength(), s0 = i.getSrc0Length(),
          s1 = i.getSourceCount() > 1 ? i.getSrc1Length() : 0;
      if (dl < 0 || s0 < 0 || s1 < 0) {
        f.use.set();
        f.touch.set();
        return f;
      }
      readOp(i.getSource(0), s0);
      if (i.getSourceCount() > 1)
        readOp(i.getSource(1), s1);
      writeOp(i.getDestination(), dl);
    } else {
      for (unsigned s = 0; s < i.getSourceCount(); s++)
        readOp(i.getSource(s), -1);
      if (os.supportsDestination())
        writeOp(i.getDestination(), -1);
    }
    f.touch |= f.use;
    return f;
  }

  struct GrfLive {
    std::vector<DwSet> in;
    std::vector<DwSet> touch;
    DwSet atCf;
  };

  GrfLive grfLiveness(Kernel &k, const CfDepth &c) {
    size_t n = c.lin.size();
    std::unordered_map<const Instruction *, size_t> ixOf;
    for (size_t ix = 0; ix < n; ix++)
      ixOf[c.lin[ix]] = ix;
    std::unordered_map<const Block *, size_t> blockStart;
    std::vector<bool> isStart(n, false);
    for (const Block *b : k.getBlockList())
      if (!b->getInstList().empty()) {
        size_t ix = ixOf[b->getInstList().front()];
        blockStart[b] = ix;
        isStart[ix] = true;
      }
    std::vector<DwSet> use(n), def(n);
    std::vector<std::vector<size_t>> succ(n);
    GrfLive L;
    L.touch.resize(n);
    for (size_t ix = 0; ix < n; ix++) {
      const Instruction *i = c.lin[ix];
      GrfFoot f = grfFoot(*i, (r.indirectBounded && !m_grfUnknown)
                                     ? &m_indirectGrfs
                                     : nullptr);
      use[ix] = f.use;
      def[ix] = f.def;
      L.touch[ix] = f.touch;
      if (getenv("XLAT_DUMP_GRF") && f.use.all())
        printf("GRF use-all: %s\n", fmt(m12, *i).c_str());
      if (ix + 1 < n && !i->hasInstOpt(InstOpt::EOT))
        succ[ix].push_back(ix + 1);
      for (unsigned s = 0; s < i->getSourceCount(); s++) {
        const Operand &o = i->getSource(s);
        if (o.getKind() != Operand::Kind::LABEL || !o.getTargetBlock())
          continue;
        auto it = blockStart.find(o.getTargetBlock());
        if (it != blockStart.end())
          succ[ix].push_back(it->second);
      }
    }
    L.in.assign(n, DwSet());
    std::vector<DwSet> out(n);
    for (bool changed = true; changed;) {
      changed = false;
      for (size_t k2 = n; k2-- > 0;) {
        DwSet o;
        for (size_t sx : succ[k2])
          o |= L.in[sx];
        out[k2] = o;
        DwSet in = use[k2] | (o & ~def[k2]);
        if (in != L.in[k2]) {
          L.in[k2] = in;
          changed = true;
        }
      }
    }
    for (size_t ix = 0; ix < n; ix++) {
      if (c.lin[ix]->getOpSpec().isBranching())
        L.atCf |= out[ix];
      if (isStart[ix])
        L.atCf |= L.in[ix];
    }
    // r0 (thread header, read by the guard cmp) is never a temporary
    for (int d = 0; d < 8; d++)
      L.atCf.set(d);
    if (getenv("XLAT_DUMP_GRFLIVE")) {
      size_t allUse = 0, maxIn = 0;
      std::map<std::string, size_t> why;
      for (size_t ix = 0; ix < n; ix++) {
        if (use[ix].all()) {
          allUse++;
          const Instruction *i = c.lin[ix];
          std::string k = i->getOpSpec().mnemonic.str();
          if (i->getOpSpec().isAnySendFormat())
            k += " len=" + std::to_string(i->getDstLength()) + "/" +
                 std::to_string(i->getSrc0Length()) + "/" +
                 std::to_string(i->getSrc1Length());
          why[k]++;
        }
        maxIn = std::max(maxIn, L.in[ix].count());
      }
      printf("GRFLIVE insts=%zu fullUse=%zu atCf=%zu/%d maxLiveIn=%zu\n", n,
             allUse, L.atCf.count(), NUM_DW, maxIn);
      for (auto &w : why)
        printf("GRFLIVE   fullUse %s x%zu\n", w.first.c_str(), w.second);
    }
    return L;
  }

  // GRF liveness of the Gen11 input (lazily computed; same analysis as the
  // fused-EU pass). Used when a lowering needs a temporary and no register
  // is unused kernel-wide: any bytes dead after the instruction will do.
  Kernel *m_k11 = nullptr;
  std::unique_ptr<GrfLive> m_live11;
  std::unordered_map<const Instruction *, size_t> m_ix11;
  int m_deadTempCalls = 0;

  const GrfLive &live11() {
    if (!m_live11) {
      CfDepth c = divergenceDepth(*m_k11);
      m_live11.reset(new GrfLive(grfLiveness(*m_k11, c)));
      for (size_t ix = 0; ix < c.lin.size(); ix++)
        m_ix11[c.lin[ix]] = ix;
    }
    return *m_live11;
  }
  // dwords live after Gen11 instruction i (it is never a branch or EOT here)
  DwSet liveAfter11(const Instruction &i) {
    const GrfLive &L = live11();
    auto it = m_ix11.find(&i);
    if (it == m_ix11.end()) {
      DwSet all;
      return all.set();
    }
    return it->second + 1 < L.in.size() ? L.in[it->second + 1] : DwSet();
  }
  static DwSet opndDw(const Operand &o, int es, bool isDst) {
    DwSet d;
    if (o.getKind() == Operand::Kind::DIRECT && o.getDirRegName() == RegName::GRF_R) {
      std::bitset<NUM_DW * 4> by;
      if (operandBytes(o, es, isDst, by))
        bytesToDw(by, &d, nullptr);
      else
        d.set();
    } else if (o.getKind() == Operand::Kind::INDIRECT) {
      d.set();
    }
    return d;
  }
  // byte address (reg*32 + offset) of `bytes` packed bytes that are dead
  // after Gen11 instruction i and do not overlap `avoid`; -1 if none.
  // Never r0; prefers high registers.
  int deadTemp(const Instruction &i, int bytes, const Operand *avoid) {
    int es = (int)i.getExecSize();
    DwSet bad = liveAfter11(i);
    if (avoid)
      bad |= opndDw(*avoid, es, false);
    int ndw = (std::max(bytes, 4) + 3) / 4;
    bool mutate = getenv("XLAT_TEST_MUTATE_TEMP") &&
                  atoi(getenv("XLAT_TEST_MUTATE_TEMP")) == m_deadTempCalls;
    m_deadTempCalls++;
    if (mutate) // self-test of the verifier's temp liveness rule only
      bad = ~bad;
    for (int g = NUM_GRF - 1; g >= 1; g--) {
      int span = ndw > 8 ? 16 : 8; // 2 GRFs for 64-byte temps
      if (ndw > 8 && g + 1 >= NUM_GRF)
        continue;
      for (int o = span - ndw; o >= 0; o -= std::max(ndw, 1)) {
        bool ok = true;
        for (int d = 0; d < ndw && ok; d++)
          ok = !bad[g * 8 + o + d];
        if (ok)
          return g * 32 + o * 4;
      }
    }
    return -1;
  }

  // Where a thread whose channels are all off can resume. Its channels
  // were disabled by branches of the divergent regions that contain the
  // instruction, so they reconverge at a branch target or fall-through
  // inside the union of those regions, or at its end. Values live there
  // are what the off thread still needs; anything else it may lose.
  const CfDepth *m_cf = nullptr;
  const FlagLive *m_flive = nullptr;
  const GrfLive *m_glive = nullptr;
  struct Resume {
    unsigned flags = 0;
    DwSet grf;
  };
  std::map<std::pair<int, int>, Resume> m_resumeCache;

  std::pair<int, int> spanOf(size_t ix) const {
    int lo = (int)ix, hi = (int)ix + 1;
    for (auto &rg : m_cf->regions)
      if (rg.first <= (int)ix && (int)ix < rg.second) {
        lo = std::min(lo, rg.first);
        hi = std::max(hi, rg.second);
      }
    return {lo, hi};
  }

  const Resume &resumeAt(size_t ix) {
    std::pair<int, int> sp = spanOf(ix);
    auto it = m_resumeCache.find(sp);
    if (it != m_resumeCache.end())
      return it->second;
    Resume R;
    int n = (int)m_cf->lin.size();
    for (int t = sp.first; t <= sp.second && t < n; t++)
      if (m_cf->resume[t] || t == sp.second) {
        R.flags |= m_flive->in[t];
        R.grf |= m_glive->in[t];
      }
    for (int d = 0; d < 8; d++) // r0: thread header, read by the guard cmp
      R.grf.set(d);
    return m_resumeCache.emplace(sp, R).first->second;
  }

  // a dword that is dead at linear index lo, dead wherever an off thread
  // may resume, and untouched by linear instructions [lo, hi]; -1 if none.
  // Prefers high registers.
  int pickTempDw(const GrfLive &G, size_t lo, size_t hi) {
    const DwSet &resumeLive = resumeAt(lo).grf;
    if (!m_grfUnknown) // a register no instruction ever names: dead everywhere
      for (int g = NUM_GRF - 2; g >= 1; g--)
        if (!m_grfUsed[g])
          for (int d = 7; d >= 0; d--)
            if (!m_tempTaken[g * 8 + d] && !G.touch[lo][g * 8 + d] &&
                !resumeLive[g * 8 + d])
              return g * 8 + d;
    DwSet bad = resumeLive | G.in[lo];
    for (size_t ix = lo; ix <= hi && ix < G.touch.size(); ix++)
      bad |= G.touch[ix];
    bad |= m_tempTaken; // reserved by an overlapping window
    for (int d = NUM_DW - 1; d >= 8; d--)
      if (!bad[d])
        return d;
    return -1;
  }
  DwSet m_tempTaken;
  std::set<std::pair<int, int>> m_tempSlots; // (reg, dword) ever used

  // a scalar GRF operand that lies in a temp dword this pass handed out
  bool isTempSlot(const Operand &o) const {
    if (o.getKind() != Operand::Kind::DIRECT ||
        o.getDirRegName() != RegName::GRF_R)
      return false;
    int ts = std::max(1, (int)TypeSizeInBitsWithDefault(o.getType(), 32) / 8);
    int byte = o.getDirRegRef().subRegNum * ts;
    return ts <= 4 &&
           m_tempSlots.count({o.getDirRegRef().regNum, byte / 4}) != 0;
  }

  /////////////////////////////////////////////////////////////////////////
  // jmpi -> goto/join. PRM vol02a jmpi: "Jmpi instruction with non-uniform
  // predicates or reg32 source cannot be used when EU Fusion is enabled".
  // Like IGC on TGL (FlowGraph::convertJmpiToGoto + processGoto) every jmpi
  // becomes a goto, so a thread with no active channel can never take a
  // raw jump over channels parked ahead of it:
  //   forward  (P) jmpi L -> [(W) and (1) fT P 1] (Pw.anyWh) goto (W) JIP L
  //                          + join at L
  //   backward (P) jmpi H -> (Pw.anyWh) goto.b (W) F H + join at F (= G+1)
  // Gen12 PcIP model (PRM vol09/vol02a): a channel runs an instruction iff
  // its PcIP equals IP; goto parks predicated channels at UIP and, if none
  // continue, jumps to JIP. Every "no channel active" jump (JIP) must not
  // pass a point where channels may be parked; parking points are taken
  // statically from every branch (an over-approximation, like IGC's).
  static bool isStructCf(const Instruction &i) {
    switch (i.getOp()) {
    case Op::IF:
    case Op::ELSE:
    case Op::ENDIF:
    case Op::WHILE:
    case Op::BREAK:
    case Op::CONT:
    case Op::GOTO:
    case Op::JOIN:
      return true;
    default:
      return false;
    }
  }

  // SIMD width of the dispatch: --simd, else the exec size of structured
  // control flow (it must cover every channel), else channel coverage
  int cfWidth(Kernel &k) {
    if (m_simd == 8 || m_simd == 16 || m_simd == 32)
      return m_simd;
    int w = 0;
    for (Block *b : k.getBlockList())
      for (Instruction *i : b->getInstList())
        if (isStructCf(*i))
          w = std::max(w, (int)i->getExecSize());
    return w >= 8 ? w : coverageWidth(k);
  }

  struct LinK {
    std::vector<Instruction *> v;
    std::vector<Block *> blk;
    std::unordered_map<const Block *, int> start;
    std::vector<bool> isStart;
  };
  static LinK linK(Kernel &k) {
    LinK L;
    for (Block *b : k.getBlockList()) {
      L.start[b] = (int)L.v.size();
      for (Instruction *i : b->getInstList()) {
        L.v.push_back(i);
        L.blk.push_back(b);
      }
    }
    L.isStart.assign(L.v.size() + 1, false);
    for (auto &kv : L.start)
      L.isStart[kv.second] = true;
    return L;
  }
  static int lblPos(const LinK &L, const Instruction &i, int s) {
    if ((int)i.getSourceCount() <= s)
      return -1;
    const Operand &o = i.getSource(s);
    if (o.getKind() != Operand::Kind::LABEL || !o.getTargetBlock())
      return -1;
    auto it = L.start.find(o.getTargetBlock());
    return it == L.start.end() ? -1 : it->second;
  }

  // Where each branch may park channels: target t is pending at positions
  // lo <= p < hi.
  struct Park {
    int lo, hi, t, from;
  };
  static std::vector<Park> parkings(const LinK &L) {
    std::vector<Park> ps;
    int n = (int)L.v.size();
    for (int x = 0; x < n; x++) {
      const Instruction &i = *L.v[x];
      int j = lblPos(L, i, 0), u = lblPos(L, i, 1);
      auto fwd = [&](int t) {
        if (t > x)
          ps.push_back({x + 1, t, t, x});
      };
      switch (i.getOp()) {
      case Op::IF:
        fwd(j);
        fwd(u);
        break;
      case Op::ELSE:
      case Op::BREAK:
      case Op::CONT:
        fwd(u);
        break;
      case Op::GOTO:
        if (u > x)
          fwd(u);
        else if (u >= 0) // backward: non-looping channels wait at x+1
          ps.push_back({u, x + 1, x + 1, x});
        break;
      case Op::WHILE:
        if (j >= 0 && j <= x)
          ps.push_back({j, x + 1, x + 1, x});
        break;
      default:
        break;
      }
    }
    return ps;
  }
  // minPend[p] = nearest parking target pending at p (INT_MAX if none);
  // with skipNext, targets at p+1 are ignored: every branch's "no channel
  // active" jump only fires if no channel has PcIP == IP+1 (PRM vol02a
  // pseudocode), so channels parked right behind it never get skipped.
  static std::vector<int> minPending(const std::vector<Park> &ps, int n,
                                     bool skipNext = false) {
    std::vector<std::vector<int>> add(n + 1), rem(n + 1);
    for (const Park &p : ps) {
      if (p.lo < 0 || p.lo >= p.hi)
        continue;
      add[std::min(p.lo, n)].push_back(p.t);
      rem[std::min(p.hi, n)].push_back(p.t);
    }
    std::multiset<int> act;
    std::vector<int> mp(n, INT32_MAX);
    for (int p = 0; p < n; p++) {
      for (int t : rem[p])
        act.erase(act.find(t));
      for (int t : add[p])
        act.insert(t);
      auto it = skipNext ? act.upper_bound(p + 1) : act.begin();
      if (it != act.end())
        mp[p] = *it;
    }
    return mp;
  }

  // Are flag bits [base, base+w) all equal at linear index g, because the
  // same block defines them with NoMask, unpredicated condmod writes from
  // scalar or immediate sources only, all computing the same value?
  // skipOff: ignore writes predicated on the inverted guard (SAVEF flag
  // restores); they run only on a thread with no active channel, where the
  // goto that reads the flag does nothing.
  template <typename InstPtr>
  static bool flagBitsUniform(const std::vector<InstPtr> &v,
                              const std::vector<bool> &isStart, int g,
                              int base, int w, bool skipOff = false,
                              const std::function<bool(const Operand &)>
                                  *isSlot = nullptr) {
    uint64_t need = bitRange(base, w), got = 0;
    const Instruction *proto = nullptr;
    auto scalarSrcs = [](const Instruction &i) {
      for (unsigned s = 0; s < i.getSourceCount(); s++) {
        const Operand &o = i.getSource(s);
        if (o.getKind() == Operand::Kind::IMMEDIATE)
          continue;
        if (o.getKind() != Operand::Kind::DIRECT)
          return false;
        Region rg = o.getRegion();
        if (!(rg.getVt() == Region::Vert::VT_0 &&
              (rg.getHz() == Region::Horz::HZ_0 ||
               rg.getWi() == Region::Width::WI_1)))
          return false;
      }
      return true;
    };
    for (int k = g; k-- > 0;) {
      if (isStart[k + 1]) // only this block: other paths may reach g
        break;
      const Instruction &i = *v[k];
      uint64_t wb = 0;
      if (writesCondFlag(i))
        wb |= bitRange(predBase(i) + chStart(i), (int)i.getExecSize());
      if (i.getOpSpec().supportsDestination() && isFlagOpnd(i.getDestination()))
        wb |= flagOpndBits(i.getDestination(), (int)i.getExecSize(), true);
      uint64_t mine = wb & need & ~got;
      if (mine && skipOff && i.is(Op::MOV) && i.hasPredication() &&
          i.getPredication().inverse && isFlagOpnd(i.getDestination()) &&
          i.getSource(0).getKind() == Operand::Kind::DIRECT &&
          i.getSource(0).getDirRegName() == RegName::GRF_R)
        mine = 0;
      // A save/restore pair the translator inserted around a borrowed flag
      // (Wa_1407528679 any-channel guard): "(W) mov slot = fN" ...
      // "(W) mov fN = slot" with no other write to the slot between restores
      // exactly what was saved, so the scan continues from before the save
      // (MPSImageLanczosScale: the loop's backward jmpi flag is a uniform
      // cmp, saved/restored around the guard). Only when the caller can tell
      // translator temp slots (the verifier), and only within this block.
      if (mine && isSlot && i.is(Op::MOV) && !i.hasPredication() &&
          i.getMaskCtrl() == MaskCtrl::NOMASK &&
          isFlagOpnd(i.getDestination()) && (*isSlot)(i.getSource(0))) {
        const Operand &slot = i.getSource(0), &fl = i.getDestination();
        int s = k;
        bool saved = false;
        while (s-- > 0 && !isStart[s + 1]) {
          const Instruction &q = *v[s];
          if (!q.getOpSpec().supportsDestination())
            continue;
          const Operand &d = q.getDestination();
          if (d.getKind() != Operand::Kind::DIRECT ||
              d.getDirRegName() != RegName::GRF_R)
            continue;
          // bytes written vs the slot's bytes (the guard itself writes other
          // dwords of the same register, e.g. r108.8 next to slot r108.7)
          auto tsz = [](const Operand &o) {
            return std::max(1, (int)TypeSizeInBitsWithDefault(o.getType(), 32) / 8);
          };
          int sb = slot.getDirRegRef().regNum * 32 +
                   slot.getDirRegRef().subRegNum * tsz(slot);
          int dsz = tsz(d), hs = d.getRegion().getHz() == Region::Horz::HZ_INVALID
                                 ? 1 : std::max(1, (int)d.getRegion().getHz());
          int db = d.getDirRegRef().regNum * 32 + d.getDirRegRef().subRegNum * dsz;
          int de = db + ((int)q.getExecSize() - 1) * hs * dsz + dsz;
          if (q.getOpSpec().isAnySendFormat())
            de = db + 32 * 32;   // a send's destination: assume the worst
          if (de <= sb || db >= sb + tsz(slot))
            continue;
          saved = q.is(Op::MOV) && !q.hasPredication() &&
                  q.getMaskCtrl() == MaskCtrl::NOMASK &&
                  q.getExecSize() == ExecSize::SIMD1 &&
                  d.getDirRegRef().subRegNum ==
                      slot.getDirRegRef().subRegNum &&
                  d.getType() == slot.getType() &&
                  isFlagOpnd(q.getSource(0)) &&
                  q.getSource(0).getDirRegName() == fl.getDirRegName() &&
                  q.getSource(0).getDirRegRef().regNum ==
                      fl.getDirRegRef().regNum &&
                  q.getSource(0).getDirRegRef().subRegNum ==
                      fl.getDirRegRef().subRegNum &&
                  q.getSource(0).getType() == fl.getType();
          break; // the nearest write to the slot's register decides
        }
        if (!saved)
          return false;
        k = s; // resume above the save: the loop's k-- visits v[s-1] next
        continue;
      }
      if (mine) {
        if (i.hasPredication() || i.getMaskCtrl() != MaskCtrl::NOMASK ||
            !writesCondFlag(i) || isFlagOpnd(i.getDestination()) ||
            !scalarSrcs(i))
          return false;
        if (!proto) {
          proto = &i;
        } else {
          if (i.getOp() != proto->getOp() ||
              i.getFlagModifier() != proto->getFlagModifier() ||
              i.getSourceCount() != proto->getSourceCount())
            return false;
          for (unsigned s = 0; s < i.getSourceCount(); s++)
            if (!opDiff(i.getSource(s), proto->getSource(s), true, true)
                     .empty())
              return false;
        }
        got |= mine;
        if ((got & need) == need)
          return true;
      }
    }
    return false;
  }

  // Cross-block version: on every path from the kernel entry to linear
  // index g, the last write of flag bits [base, base+w) must be ONE
  // instruction writing all of them, NoMask, unpredicated, a condmod with
  // scalar or immediate sources only (so every bit gets the same value).
  // Paths follow fall-through (except after EOT or an unpredicated jmpi)
  // and every label operand; extra infeasible paths only make it stricter.
  // A kernel's own flag spill is followed too: when the last write is a
  // reload "(W) mov (1) fX:uw rN.m<0;1,0>:uw", every path back from it must
  // reach, as the slot's nearest write, a save "(W) mov (1) rN.m:uw fY:uw",
  // and the same bits of fY must be uniform at that save (depth-limited).
  // (MPSCNNPooling, Vision: f1.1 from a scalar cmp is saved to r92.9 and
  // reloaded into f1.0 a block later for "(W&~f1.0) jmpi"; without this the
  // jmpi needed a widening flag and none was free.)
  template <typename InstPtr>
  static bool flagBitsUniformCfg(
      const std::vector<InstPtr> &v,
      const std::unordered_map<const Block *, int> &start, int g, int base,
      int w, bool skipOff = false, int depth = 0) {
    if (getenv("XLAT_TEST_MUTATE_UNIF") && !skipOff)
      return true; // self-test of the verifier only (translator side lies)
    int n = (int)v.size();
    uint64_t need = bitRange(base, w);
    std::vector<std::vector<int>> pred(n + 1);
    for (int p = 0; p < n; p++) {
      const Instruction &i = *v[p];
      bool stop = (i.getOpSpec().isAnySendFormat() && i.hasInstOpt(InstOpt::EOT)) ||
                  (i.is(Op::JMPI) && !i.hasPredication());
      if (!stop && p + 1 <= n)
        pred[p + 1].push_back(p);
      for (unsigned s = 0; s < i.getSourceCount(); s++) {
        const Operand &o = i.getSource(s);
        if (o.getKind() != Operand::Kind::LABEL)
          continue;
        auto it = start.find(o.getTargetBlock());
        if (it == start.end())
          return false;
        pred[it->second].push_back(p);
      }
    }
    auto scalarSrcs = [](const Instruction &i) {
      for (unsigned s = 0; s < i.getSourceCount(); s++) {
        const Operand &o = i.getSource(s);
        if (o.getKind() == Operand::Kind::IMMEDIATE)
          continue;
        if (o.getKind() != Operand::Kind::DIRECT)
          return false;
        Region rg = o.getRegion();
        if (!(rg.getVt() == Region::Vert::VT_0 &&
              (rg.getHz() == Region::Horz::HZ_0 ||
               rg.getWi() == Region::Width::WI_1)))
          return false;
      }
      return true;
    };
    // does q write any of the bytes [sb, sb+sz) of the GRF file (r0 = 0)?
    auto writesGrf = [](const Instruction &q, int sb, int sz) {
      if (!q.getOpSpec().supportsDestination())
        return false;
      const Operand &d = q.getDestination();
      if (d.getKind() == Operand::Kind::INDIRECT)
        return true; // unknown target: assume the worst
      if (d.getKind() != Operand::Kind::DIRECT ||
          d.getDirRegName() != RegName::GRF_R)
        return false;
      int dsz = std::max(1, (int)TypeSizeInBitsWithDefault(d.getType(), 32) / 8);
      int hs = d.getRegion().getHz() == Region::Horz::HZ_INVALID
                   ? 1 : std::max(1, (int)d.getRegion().getHz());
      int db = d.getDirRegRef().regNum * 32 + d.getDirRegRef().subRegNum * dsz;
      int de = db + ((int)q.getExecSize() - 1) * hs * dsz + dsz;
      if (q.getOpSpec().isAnySendFormat()) // response length, else the worst
        de = db + 32 * (q.getDstLength() >= 0 ? q.getDstLength() : 32);
      return de > sb && db < sb + sz;
    };
    auto is16 = [](const Operand &o) {
      return TypeSizeInBitsWithDefault(o.getType(), 0) == 16;
    };
    // Unconditional for this purpose: no predicate, or (translated code,
    // skipOff) a Wa_1407528679 guard "(W&g.anyNh)": it only skips the write on
    // a thread with no active channel, where the goto reading the flag does
    // nothing.
    auto uncond = [&](const Instruction &q) {
      if (!q.hasPredication())
        return true;
      PredCtrl f = q.getPredication().function;
      return skipOff && !q.getPredication().inverse &&
             (f == PredCtrl::ANY8H || f == PredCtrl::ANY16H ||
              f == PredCtrl::ANY32H);
    };
    // the reload at k: are bits [base, base+w) uniform at every save that
    // can have filled its slot?
    auto reloadUniform = [&](int k) -> bool {
      const Instruction &r = *v[k];
      const Operand &fd = r.getDestination(), &sl = r.getSource(0);
      if (depth >= 4 || r.getExecSize() != ExecSize::SIMD1 || !is16(fd) ||
          !is16(sl) || sl.getSrcModifier() != SrcModifier::NONE ||
          sl.getRegion().getVt() != Region::Vert::VT_0)
        return false;
      uint64_t fbits = flagOpndBits(fd, 1, true);
      if ((fbits & need) != need)
        return false;
      int fbase = __builtin_ctzll(fbits);
      int sb = sl.getDirRegRef().regNum * 32 + sl.getDirRegRef().subRegNum * 2;
      std::vector<bool> vis(n + 1, false);
      std::vector<int> wl{k};
      bool any = false;
      while (!wl.empty()) {
        int x = wl.back();
        wl.pop_back();
        if (pred[x].empty())
          return false; // the slot may be unwritten on some path
        for (int q : pred[x]) {
          if (vis[q])
            continue;
          vis[q] = true;
          const Instruction &p = *v[q];
          if (!writesGrf(p, sb, 2)) {
            wl.push_back(q);
            continue;
          }
          const Operand &d = p.getDestination(), &s0 = p.getSource(0);
          bool save = p.is(Op::MOV) && uncond(p) &&
                      p.getMaskCtrl() == MaskCtrl::NOMASK &&
                      p.getExecSize() == ExecSize::SIMD1 &&
                      d.getKind() == Operand::Kind::DIRECT &&
                      d.getDirRegName() == RegName::GRF_R && is16(d) &&
                      d.getDstModifier() == DstModifier::NONE &&
                      d.getDirRegRef().regNum * 32 +
                              d.getDirRegRef().subRegNum * 2 == sb &&
                      isFlagOpnd(s0) && is16(s0) &&
                      s0.getSrcModifier() == SrcModifier::NONE;
          if (!save)
            return false;
          int sbase = __builtin_ctzll(flagOpndBits(s0, 1, false));
          if (!flagBitsUniformCfg(v, start, q, base - fbase + sbase, w,
                                  skipOff, depth + 1))
            return false;
          any = true;
        }
      }
      return any;
    };
    std::vector<bool> seen(n + 1, false);
    std::vector<int> work{g};
    while (!work.empty()) {
      int x = work.back();
      work.pop_back();
      if (pred[x].empty())
        return false; // kernel entry (or unreachable) with the bits unwritten
      for (int k : pred[x]) {
        if (seen[k])
          continue;
        seen[k] = true;
        const Instruction &i = *v[k];
        uint64_t wb = 0;
        if (writesCondFlag(i))
          wb |= bitRange(predBase(i) + chStart(i), (int)i.getExecSize());
        if (i.getOpSpec().supportsDestination() && isFlagOpnd(i.getDestination()))
          wb |= flagOpndBits(i.getDestination(), (int)i.getExecSize(), true);
        if (wb & need && skipOff && i.is(Op::MOV) && i.hasPredication() &&
            i.getPredication().inverse && isFlagOpnd(i.getDestination()) &&
            i.getSource(0).getKind() == Operand::Kind::DIRECT &&
            i.getSource(0).getDirRegName() == RegName::GRF_R)
          wb = 0; // SAVEF restore on the off thread (see flagBitsUniform)
        if (!(wb & need)) {
          work.push_back(k); // keep walking back
          continue;
        }
        // a guard's flag restore "(W) mov fN slot" returns the value its
        // save "(W) mov slot fN" took earlier in the block (verifyGuards
        // checks the pairing): continue from the save
        if (i.is(Op::MOV) && uncond(i) &&
            i.getMaskCtrl() == MaskCtrl::NOMASK && isFlagOpnd(i.getDestination()) &&
            i.getSource(0).getKind() == Operand::Kind::DIRECT &&
            i.getSource(0).getDirRegName() == RegName::GRF_R) {
          if (i.hasPredication()) { // guarded: only the general reload rule
            if (!reloadUniform(k))
              return false;
            continue;
          }
          int sv = -1;
          for (int q = k - 1; q >= 0; q--) {
            const Instruction &p = *v[q];
            if (p.is(Op::MOV) && !p.hasPredication() &&
                p.getDestination().getKind() == Operand::Kind::DIRECT &&
                p.getDestination().getDirRegName() == RegName::GRF_R &&
                p.getDestination().getDirRegRef().regNum ==
                    i.getSource(0).getDirRegRef().regNum &&
                p.getDestination().getDirRegRef().subRegNum ==
                    i.getSource(0).getDirRegRef().subRegNum &&
                isFlagOpnd(p.getSource(0)) &&
                flagOpndBits(p.getSource(0), 1, false) ==
                    flagOpndBits(i.getDestination(), 1, true)) {
              sv = q;
              break;
            }
            bool blockStart = false;
            for (auto &kv : start)
              blockStart |= kv.second == q;
            if (blockStart)
              break; // guards never span blocks
          }
          if (sv < 0) {
            if (!reloadUniform(k))
              return false;
            continue; // this path's bits are settled at the save(s)
          }
          work.push_back(sv);
          continue;
        }
        if ((wb & need) != need || i.hasPredication() ||
            i.getMaskCtrl() != MaskCtrl::NOMASK || !writesCondFlag(i) ||
            isFlagOpnd(i.getDestination()) || !scalarSrcs(i))
          return false;
      }
    }
    return true;
  }

  // move the instructions after `it` into a new block right after b
  Block *splitAfter(Kernel &k, Block *b, InstList::iterator it) {
    InstList &il = b->getInstList();
    auto nx = std::next(it);
    BlockList &bl = k.getBlockList();
    auto bit = std::find(bl.begin(), bl.end(), b);
    if (nx == il.end()) {
      auto nb = std::next(bit);
      return nb == bl.end() ? nullptr : *nb;
    }
    Block *nb = k.createBlock();
    nb->setPC((*nx)->getPC());
    for (auto i2 = nx; i2 != il.end();) {
      nb->appendInstruction(*i2);
      i2 = il.erase(i2);
    }
    bl.insert(std::next(bit), nb);
    return nb;
  }

  int m_cfW = 0; // dispatch width used for converted gotos
  std::unordered_set<const Instruction *> m_newGotos, m_newJoins;

  Instruction *newJoin(Kernel &k, int w) {
    Instruction *j = k.createBranchInstruction(
        m12.lookupOpSpec(Op::JOIN), Predication(), REGREF_ZERO_ZERO,
        (ExecSize)w, ChannelOffset::M0, MaskCtrl::NORMAL, BranchCtrl::OFF);
    m_newJoins.insert(j);
    return j;
  }

  // a join at the start of block b (reusing one that is already there);
  // the join gets a block of its own so its fall-through has a label
  void joinAtStart(Kernel &k, Block *b, int w) {
    InstList &il = b->getInstList();
    if (!il.empty() && il.front()->is(Op::JOIN))
      return;
    Instruction *j = newJoin(k, w);
    j->setPC(il.empty() ? b->getPC() : il.front()->getPC());
    b->insertInstBefore(il.begin(), j);
    splitAfter(k, b, il.begin());
  }

  bool convertJmpi(Kernel &k) {
    const int W = cfWidth(k);
    m_cfW = W;
    PredCtrl anyW = W == 32 ? PredCtrl::ANY32H
                    : W == 16 ? PredCtrl::ANY16H
                              : PredCtrl::ANY8H;
    LinK L0 = linK(k);
    int n = (int)L0.v.size();
    bool any = false;
    for (Instruction *i : L0.v)
      any |= i->is(Op::JMPI);
    if (!any)
      return true;
    CfDepth cfd = divergenceDepth(k);
    FlagLive live = flagLiveness(k, cfd);

    // 1. decide predicates and replace each jmpi by a goto (labels fixed up
    //    below)
    struct G {
      Instruction *go;
      Block *tgt;  // UIP block (fwd target / bwd loop head)
      bool bwd;
    };
    std::vector<G> gs;
    bool ok = true;
    for (int g = 0; g < n; g++) {
      Instruction *jm = L0.v[g];
      if (!jm->is(Op::JMPI))
        continue;
      const Operand &t0 = jm->getSource(0);
      if (t0.getKind() != Operand::Kind::LABEL || !t0.getTargetBlock()) {
        r.error(jm->getPC(), "jmpi without a label target: " + fmt(m12, *jm));
        ok = false;
        continue;
      }
      Block *tb = const_cast<Block *>(t0.getTargetBlock());
      int T = L0.start[tb];
      bool bwd = T <= g;
      Predication pr;
      RegRef fl = REGREF_ZERO_ZERO;
      Instruction *widen = nullptr;
      if (jm->hasPredication()) {
        if (jm->getPredication().function != PredCtrl::SEQ) {
          r.error(jm->getPC(), "jmpi predicate form not handled: " +
                                   fmt(m12, *jm));
          ok = false;
          continue;
        }
        int pbase = predBase(*jm);
        bool wideOk = W <= 16 || pbase % 32 == 0;
        if (wideOk && (flagBitsUniform(L0.v, L0.isStart, g, pbase, W) ||
                       flagBitsUniformCfg(L0.v, L0.start, g, pbase, W))) {
          fl = jm->getFlagReg();
          r.jmpiUniform++;
        } else {
          // (W) and (1) fT P 1 into a flag dead after the jump
          unsigned psub = subAny(bitRange(pbase, 1));
          unsigned after = (g + 1 < n ? live.in[g + 1] : 0) |
                           (T < n ? live.in[T] : 0);
          int pick = -1; // 16-bit subreg index, or 4/5 for whole f0/f1
          for (int kk = 3; kk >= 0 && W <= 16 && pick < 0; kk--) {
            unsigned m = 1u << kk;
            if (!(m & after) && (m == psub || !(m & live.in[g])))
              pick = kk;
          }
          for (int fn = 1; fn >= 0 && W == 32 && pick < 0; fn--) {
            unsigned m = 3u << (2 * fn);
            if (!(m & after) && !(m & live.in[g] & ~psub))
              pick = 4 + fn;
          }
          if (pick < 0) {
            r.error(jm->getPC(), "jmpi -> goto: no flag is free for the "
                                 "widened predicate: " + fmt(m12, *jm));
            ok = false;
            continue;
          }
          widen = k.createBasicInstruction(
              m12.lookupOpSpec(Op::AND), Predication(), REGREF_ZERO_ZERO,
              ExecSize::SIMD1, ChannelOffset::M0, MaskCtrl::NOMASK,
              FlagModifier::NONE, InvalidFC::INVALID);
          ImmVal iv;
          int pfn = pbase / 32, pbit = pbase % 32;
          if (pick < 4) {
            fl = RegRef((uint16_t)(pick / 2), (uint16_t)(pick % 2));
            widen->setDirectDestination(DstModifier::NONE, RegName::ARF_F, fl,
                                        Region::Horz::HZ_1, Type::UW);
            widen->setDirectSource(
                SourceIndex::SRC0, SrcModifier::NONE, RegName::ARF_F,
                RegRef((uint16_t)pfn, (uint16_t)(pbit / 16)), Region::SRC010,
                Type::UW);
            iv = (uint16_t)1;
            widen->setImmediateSource(SourceIndex::SRC1, iv, Type::UW);
          } else {
            fl = RegRef((uint16_t)(pick - 4), (uint16_t)0);
            widen->setDirectDestination(DstModifier::NONE, RegName::ARF_F, fl,
                                        Region::Horz::HZ_1, Type::UD);
            widen->setDirectSource(SourceIndex::SRC0, SrcModifier::NONE,
                                   RegName::ARF_F,
                                   RegRef((uint16_t)pfn, (uint16_t)0),
                                   Region::SRC010, Type::UD);
            iv = (uint32_t)(1u << pbit);
            widen->setImmediateSource(SourceIndex::SRC1, iv, Type::UD);
          }
          widen->setPC(jm->getPC());
          r.jmpiWidened++;
        }
        pr = Predication(anyW, jm->getPredication().inverse);
      }
      Instruction *go = k.createBranchInstruction(
          m12.lookupOpSpec(Op::GOTO), pr, fl, (ExecSize)W, ChannelOffset::M0,
          MaskCtrl::NORMAL, bwd ? BranchCtrl::ON : BranchCtrl::OFF);
      go->setPC(jm->getPC());
      go->setLoc(jm->getLoc());
      m_newGotos.insert(go);
      // replace jm by [widen] go
      Block *b = L0.blk[g];
      InstList &il = b->getInstList();
      auto it = std::find(il.begin(), il.end(), jm);
      if (widen)
        b->insertInstBefore(it, widen);
      b->insertInstBefore(it, go);
      il.erase(it);
      gs.push_back({go, tb, bwd});
      (jm->hasPredication() ? r.jmpiPredToGoto : r.jmpiUncondToGoto)++;
    }
    if (!ok)
      return false;

    // 2. joins: at forward targets; at the fall-through of backward gotos
    std::vector<Block *> fallThru(gs.size(), nullptr);
    for (size_t q = 0; q < gs.size(); q++) {
      if (!gs[q].bwd)
        continue;
      Block *b = nullptr;
      InstList::iterator it;
      for (Block *bb : k.getBlockList()) {
        InstList &il = bb->getInstList();
        auto f = std::find(il.begin(), il.end(), gs[q].go);
        if (f != il.end()) {
          b = bb;
          it = f;
          break;
        }
      }
      Block *ft = splitAfter(k, b, it);
      if (!ft) {
        r.error(gs[q].go->getPC(), "backward jmpi at the end of the program");
        return false;
      }
      fallThru[q] = ft;
    }
    for (size_t q = 0; q < gs.size(); q++)
      joinAtStart(k, gs[q].bwd ? fallThru[q] : gs[q].tgt, W);

    // 3. labels and JIPs, on the final layout
    LinK L = linK(k);
    int nn = (int)L.v.size();
    // provisional labels so parkings() sees the new gotos' UIPs
    for (size_t q = 0; q < gs.size(); q++) {
      Instruction *go = gs[q].go;
      Block *u = gs[q].tgt;
      Block *j0 = gs[q].bwd ? fallThru[q] : u;
      go->setLabelSource(SourceIndex::SRC0, j0,
                         go->getOpSpec().implicitSrcType(0, false));
      go->setLabelSource(SourceIndex::SRC1, u, Type::INVALID);
    }
    std::vector<int> mp = minPending(parkings(L), nn);
    // blocks by start position (a position may start several empty blocks;
    // take the last, which holds the instruction)
    std::vector<Block *> blkAt(nn + 1, nullptr);
    for (Block *b : k.getBlockList())
      if (!b->getInstList().empty())
        blkAt[L.start[b]] = b;
    auto blockFor = [&](int pos) -> Block * {
      return pos >= 0 && pos < nn ? blkAt[pos] : nullptr;
    };
    // the parking points our edits added (from the new gotos)
    std::vector<Park> ourPk;
    for (Park &p : parkings(L)) {
      const Instruction *src = L.v[p.from];
      if (m_newGotos.count(src))
        ourPk.push_back(p);
    }
    std::vector<int> mpOurs = minPending(ourPk, nn);

    for (int x = 0; x < nn; x++) {
      Instruction &i = *L.v[x];
      if (m_newGotos.count(&i)) {
        int u = lblPos(L, i, 1);
        int jip = u > x ? std::min(u, mp[x]) : x + 1;
        Block *jb = blockFor(jip);
        if (!jb) {
          r.error(i.getPC(), "goto JIP outside the program");
          return false;
        }
        i.setLabelSource(SourceIndex::SRC0, jb,
                         i.getOpSpec().implicitSrcType(0, false));
      } else if (m_newJoins.count(&i)) {
        int jip = mp[x] != INT32_MAX ? mp[x] : x + 1;
        Block *jb = blockFor(jip);
        if (!jb) { // last instruction: fall through to the end
          r.error(i.getPC(), "join JIP outside the program");
          return false;
        }
        i.setLabelSource(SourceIndex::SRC0, jb,
                         i.getOpSpec().implicitSrcType(0, false));
      } else if (isStructCf(i) && !i.is(Op::WHILE)) {
        // Apple's own "no channel active" jump must not pass one of ours
        int j = lblPos(L, i, 0);
        if (j > x && mpOurs[x] != INT32_MAX && mpOurs[x] < j) {
          if (i.is(Op::IF) || i.is(Op::ELSE)) {
            r.error(i.getPC(), "jmpi -> goto would need to retarget an " +
                                   i.getOpSpec().mnemonic.str() + ": " +
                                   fmt(m12, i));
            return false;
          }
          i.setLabelSource(SourceIndex::SRC0, blockFor(mpOurs[x]),
                           i.getOpSpec().implicitSrcType(0, false));
          r.jipRetargets++;
        }
      }
    }
    r.cfWidth = W;
    return true;
  }

  // Control-flow invariant, independent of how convertJmpi chose JIPs:
  // a jump taken when no channel is active (JIP of if/else/endif/join/goto/
  // break/cont) must not pass a parking point pending at the instruction.
  // Returns the violations as (instruction index, parking target).
  static std::vector<std::pair<int, int>> jipViolations(const LinK &L) {
    int n = (int)L.v.size();
    std::vector<Park> ps = parkings(L);
    std::vector<int> mp = minPending(ps, n, true);
    std::vector<std::pair<int, int>> bad;
    for (int x = 0; x < n; x++) {
      const Instruction &i = *L.v[x];
      if (!isStructCf(i) || i.is(Op::WHILE))
        continue;
      int j = lblPos(L, i, 0);
      if (j <= x)
        continue;
      int lim = mp[x];
      if (i.is(Op::GOTO)) {
        int u = lblPos(L, i, 1);
        if (u > x)
          lim = std::min(lim, u);
      }
      if (j > lim)
        bad.push_back({x, lim});
    }
    return bad;
  }

  /////////////////////////////////////////////////////////////////////////
  // jmpi analysis (PRM vol02a: "Jmpi instruction with non-uniform
  // predicates ... cannot be used when EU Fusion is enabled"). One line per
  // predicated jmpi: direction, whether [G, L] is cleanly nested with
  // respect to every other branch target, divergence depth, and whether a
  // flag subregister is dead at G for the widened predicate.
  void analyzeJmpi(Kernel &k) {
    CfDepth c = divergenceDepth(k);
    FlagLive live = flagLiveness(k, c);
    std::unordered_map<const Block *, int> start;
    {
      int ix = 0;
      for (Block *b : k.getBlockList()) {
        start[b] = ix;
        ix += (int)b->getInstList().size();
      }
    }
    auto targets = [&](const Instruction *i) {
      std::vector<int> t;
      for (unsigned s = 0; s < i->getSourceCount(); s++) {
        const Operand &o = i->getSource(s);
        if (o.getKind() == Operand::Kind::LABEL && o.getTargetBlock()) {
          auto it = start.find(o.getTargetBlock());
          if (it != start.end())
            t.push_back(it->second);
        }
      }
      return t;
    };
    int n = (int)c.lin.size();
    for (int g = 0; g < n; g++) {
      const Instruction *j = c.lin[g];
      if (!j->is(Op::JMPI) || !j->hasPredication())
        continue;
      std::vector<int> tj = targets(j);
      if (tj.size() != 1) {
        printf("JMPI pc=%d unknown-target\n", (int)j->getPC());
        continue;
      }
      int L = tj[0];
      bool fwd = L > g;
      int lo = std::min(g, L), hi = std::max(g, L);
      bool clean = true;
      std::string why;
      for (int x = 0; x < n && clean; x++) {
        if (x == g || !c.lin[x]->getOpSpec().isBranching())
          continue;
        for (int t : targets(c.lin[x])) {
          bool xin = x > lo && x < hi, tin = t > lo && t < hi;
          if (xin != tin && !(xin && t == hi) && !(xin && t == lo)) {
            clean = false;
            why = c.lin[x]->getOpSpec().mnemonic.str();
            break;
          }
        }
      }
      unsigned fl = live.in[g] | (g + 1 < n ? live.in[g + 1] : 0) |
                    (L < n ? live.in[L] : 0);
      int freeSubs = 0;
      for (int kk = 0; kk < 4; kk++)
        freeSubs += !(fl & (1u << kk));
      unsigned own = subAny(predReadBits(*j));
      bool ownDeadAfter = !(((g + 1 < n ? live.in[g + 1] : 0) |
                             (L < n ? live.in[L] : 0)) & own);
      printf("JMPI pc=%d %s dist=%d depth=%d clean=%d%s%s free=%d ownDead=%d\n",
             (int)j->getPC(), fwd ? "fwd" : "bwd", L - g, c.depth[g], clean,
             clean ? "" : " via=", why.c_str(), freeSubs, ownDeadAfter);
    }
  }

  /////////////////////////////////////////////////////////////////////////
  // Wa_1407528679 (TGL EU fusion), following IGC's NoMaskWA (visa/SWWA.cpp).
  // Two EUs run two threads in lockstep. Under nested divergence a thread
  // whose channels are all off still executes NoMask instructions. Guard
  // each such instruction with a predicate that is true iff any channel of
  // the running thread is on:
  //     (W) mov (1|M0) fW 0
  //         cmp (N|M0) (eq)fW null:uw r0.0<0;1,0>:uw r0.0<0;1,0>:uw
  //   [ (W&fW.anyNh) mov (1|M0) fW 0xffff..   only in "all ones" mode ]
  //     (W&fW.anyNh) <instruction>            (all ones mode: (W&fW))
  // The off thread runs the guard sequence too, so fW is clobbered for it.
  // That thread only resumes at a branch target or after a branch, so a
  // flag that is dead here and never live across control flow can be
  // borrowed without saving (IGC always saves, because its register
  // allocator reserves a slot; we have none in general). Otherwise the
  // flag is saved to a never-touched GRF dword and restored after the run.
  //
  // Candidate classes:
  //   plain / explicit flag operand: guarded as above
  //   conditional modifier: the flag-register field is shared by predicate
  //     and condmod, so it cannot be guarded. If the flag it writes is never
  //     live across control flow and dst is null, a stray run on the off
  //     thread is harmless; otherwise an error for now.
  //   already predicated: counted and reported; not handled yet.
  int m_width = 0; // dispatch width the guards were built for
  std::vector<bool> m_isCand; // by linear index before insertion
  enum class FCls { NONE, GUARD, SAVEF, DSTT, SAVEFD, PREDP, HARMLESS, UNSUP };
  std::unordered_map<const Instruction *, FCls> m_cls; // fixed up front
  std::unordered_set<const Instruction *> m_guarded;

  static bool endsSegment(const Instruction &i) {
    return i.getOpSpec().isBranching();
  }

  // Wa_1808850743 (PRM vol14): "needed for all NoMask instructions inside
  // branching instruction blocks where EUs can diverge" -> depth >= 1.
  // (IGC's comment speaks of nested divergence only; Intel's text is wider.)
  bool isFusedCandidate(const Instruction &i, size_t ix, const CfDepth &c) {
    return i.getMaskCtrl() == MaskCtrl::NOMASK && !i.is(Op::SYNC) &&
           !i.is(Op::NOP) && !i.getOpSpec().isBranching() &&
           !i.hasInstOpt(InstOpt::EOT) && c.depth[ix] >= 1;
  }

  struct FlagOpt {
    unsigned sub;  // sub mask
    RegRef reg;    // as named in the predicate
    bool wide;     // whole fN (32 bits)
  };

  bool waNoMaskFusedEu(Kernel &k) {
    CfDepth c = divergenceDepth(k);
    FlagLive live = flagLiveness(k, c);
    GrfLive glive = grfLiveness(k, c);
    m_cf = &c;
    m_flive = &live;
    m_glive = &glive;
    m_resumeCache.clear();
    if (getenv("XLAT_DUMP_GRF"))
      printf("GRFLIVE atCf=%zu/%d dwords; min live-in over candidates=%zu\n",
             glive.atCf.count(), NUM_DW,
             [&] {
               size_t m = NUM_DW;
               for (size_t ix = 0; ix < c.lin.size(); ix++)
                 if (m_isCand.size() > ix && isFusedCandidate(*c.lin[ix], ix, c))
                   m = std::min(m, (glive.in[ix] | glive.atCf).count());
               return m;
             }());
    std::unordered_map<const Instruction *, size_t> ixOf;
    m_isCand.assign(c.lin.size(), false);
    for (size_t ix = 0; ix < c.lin.size(); ix++) {
      ixOf[c.lin[ix]] = ix;
      m_isCand[ix] = isFusedCandidate(*c.lin[ix], ix, c);
      const Instruction &i = *c.lin[ix];
      m_cls[&i] = classifyFused(i, ix);
    }
    if (getenv("XLAT_DUMP_FUSED")) // debug: one line per candidate
      for (size_t ix = 0; ix < c.lin.size(); ix++) {
        if (!m_isCand[ix])
          continue;
        const Instruction &i = *c.lin[ix];
        printf("FUSED es=%d choff=%d pred=%d cmod=%d send=%d depth=%d "
               "liveAtCf=%x | %s\n",
               (int)i.getExecSize(), chStart(i), i.hasPredication(),
               i.hasFlagModifier(), i.getOpSpec().isAnySendFormat(),
               c.depth[ix], live.atCf, fmt(m12, i).c_str());
      }
    const int width = dispatchWidth(k);
    m_width = width;
    bool ok = true;
    for (Block *b : k.getBlockList()) {
      InstList &il = b->getInstList();
      std::vector<InstList::iterator> seg; // one straight-line segment
      auto flush = [&]() {
        if (!guardSegment(k, b, seg, live, glive, ixOf, width))
          ok = false;
        seg.clear();
      };
      for (auto it = il.begin(); it != il.end(); ++it) {
        seg.push_back(it);
        if (endsSegment(**it))
          flush();
      }
      flush();
    }
    return ok;
  }

  // What Wa_1407528679 does with a candidate (fixed before any change):
  //   GUARD     predicate it with the guard flag
  //   SAVEF     NoMask flag write with null dst (cmp): save the flag
  //             subregisters it writes, restore them on the off thread
  //   DSTT      predicated sel (exec 1, GRF dst): write a dword temp,
  //             then a guarded mov to the real dst
  //   PREDP     already predicated (W&P), no flag write/operand: save P's
  //             16-bit subregisters, "(W&~g) mov P <all off>" (0, or ones
  //             for an inverted predicate) so the off thread runs it with no
  //             channel on, run it unchanged, restore P on the off thread
  //             (IGC's emask-predicated SLM reads in a threadgroup-reduce loop)
  //   HARMLESS  flag write that no resume point can observe
  //   UNSUP     anything else; reported as an error
  // GUARD instructions with explicit flag operands that leave no flag free
  // are rewritten to use a saved copy of their flag in a GRF (REDIRECT).
  FCls classifyFused(const Instruction &i, size_t ix) {
    if (!m_isCand[ix])
      return FCls::NONE;
    bool nullDst = !i.getOpSpec().supportsDestination() ||
                   i.getDestination().isNull();
    if (writesCondFlag(i)) {
      if (!nullDst) // flag + GRF result: both treatments (SAVEFD)
        return dsttShape(i) ? FCls::SAVEFD : FCls::UNSUP;
      uint64_t wb = bitRange(predBase(i) + chStart(i), (int)i.getExecSize());
      return (subAny(wb) & resumeAt(ix).flags) ? FCls::SAVEF
                                               : FCls::HARMLESS;
    }
    if (i.hasPredication() || i.hasFlagModifier()) {
      if (i.is(Op::SEL) && dsttShape(i))
        return FCls::DSTT;
      if (i.hasPredication() && !i.hasFlagModifier() && !hasFlagOperand(i) &&
          predReadBits(i))
        return FCls::PREDP;
      return FCls::UNSUP;
    }
    // only writes flag bits that no resume point can observe
    if (!i.getOpSpec().isAnySendFormat() && i.getOpSpec().supportsDestination() &&
        isFlagOpnd(i.getDestination()) &&
        !(subAny(flagOpndBits(i.getDestination(), (int)i.getExecSize(), true)) &
          resumeAt(ix).flags))
      return FCls::HARMLESS;
    return FCls::GUARD;
  }

  // a scalar GRF result that fits a dword temp. For sel and cmp every
  // channel that executes writes dst, so the temp needs no initial value.
  static bool dsttShape(const Instruction &i) {
    const Operand &d = i.getDestination();
    return i.getExecSize() == ExecSize::SIMD1 &&
           d.getKind() == Operand::Kind::DIRECT &&
           d.getDirRegName() == RegName::GRF_R &&
           TypeSizeInBitsWithDefault(d.getType(), 64) <= 32;
  }

  // class unless already handled
  FCls cls(const Instruction *i) const {
    auto it = m_cls.find(i);
    if (it == m_cls.end() || m_guarded.count(i))
      return FCls::NONE;
    return it->second;
  }

  // The flag subregister the predicate of iq must name so that it reads the
  // guard flag o: a predicate reads bit (named base + channel).
  static bool predNameFor(const FlagOpt &o, const Instruction &iq,
                          RegRef &name) {
    int cs = chStart(iq), es = (int)iq.getExecSize();
    if (o.wide) {
      if (cs + es > 32)
        return false;
      name = RegRef((uint16_t)o.reg.regNum, (uint16_t)0);
      return true;
    }
    int kk = 2 * o.reg.regNum + o.reg.subRegNum, q = cs / 16;
    if ((cs % 16) + es > 16 || kk < q)
      return false;
    name = RegRef((uint16_t)((kk - q) / 2), (uint16_t)((kk - q) % 2));
    return true;
  }

  static bool hasFlagOperand(const Instruction &i) {
    if (i.getOpSpec().supportsDestination() && isFlagOpnd(i.getDestination()))
      return true;
    for (unsigned s = 0; s < i.getSourceCount(); s++)
      if (isFlagOpnd(i.getSource(s)))
        return true;
    return false;
  }

  struct FAct {
    InstList::iterator it;
    FCls c;
    int tempDw;      // SAVEF / DSTT temp (SAVEFD: flag temp); -1 otherwise
    int tempDw2 = -1; // SAVEFD: dst temp
  };

  bool guardSegment(Kernel &k, Block *b,
                    const std::vector<InstList::iterator> &seg,
                    const FlagLive &live, const GrfLive &glive,
                    std::unordered_map<const Instruction *, size_t> &ixOf,
                    int width) {
    static const FlagOpt opts[] = {
        {0x8u, RegRef((uint16_t)1, (uint16_t)1), false},
        {0x4u, RegRef((uint16_t)1, (uint16_t)0), false},
        {0x2u, RegRef((uint16_t)0, (uint16_t)1), false},
        {0x1u, RegRef((uint16_t)0, (uint16_t)0), false},
        {0xCu, RegRef((uint16_t)1, (uint16_t)0), true},
        {0x3u, RegRef((uint16_t)0, (uint16_t)0), true},
    };
    bool ok = true;
    size_t p = 0;
    while (p < seg.size()) {
      Instruction *i0 = *seg[p];
      FCls c0 = cls(i0);
      if (c0 == FCls::NONE) {
        p++;
        continue;
      }
      size_t ix0 = ixOf[i0];
      if (c0 == FCls::HARMLESS || c0 == FCls::UNSUP) {
        if (c0 == FCls::HARMLESS) {
          r.waFusedHarmless++;
        } else {
          r.error(i0->getPC(), "Wa_1407528679: NoMask instruction shape not "
                               "handled: " + fmt(m12, *i0));
          ok = false;
        }
        m_guarded.insert(i0);
        p++;
        continue;
      }
      // choose the flag covering the most candidates from here
      const FlagOpt *best = nullptr;
      size_t bestEnd = p, bestCount = 0;
      bool bestSave = false;
      for (int pass = 0; pass < 2 && !best; pass++) {
        for (const FlagOpt &o : opts) {
          if (!o.wide && width == 32)
            continue;
          bool free = !(live.in[ix0] & o.sub) &&
                      !(resumeAt(ix0).flags & o.sub);
          if (pass == 0 && !free)
            continue;
          size_t e = p, count = 0;
          for (; e < seg.size(); e++) {
            const Instruction &iq = **seg[e];
            if (subAny(flagTouchBits(iq)) & o.sub)
              break;
            FCls cq = cls(&iq);
            if (cq == FCls::UNSUP)
              break;
            RegRef nm;
            if (cq == FCls::GUARD && !predNameFor(o, iq, nm))
              break;
            if (cq == FCls::GUARD || cq == FCls::SAVEF || cq == FCls::DSTT ||
                cq == FCls::SAVEFD || cq == FCls::PREDP)
              count++;
          }
          if (count && (count > bestCount ||
                        (count == bestCount && best && best->wide && !o.wide))) {
            best = &o;
            bestEnd = e;
            bestCount = count;
            bestSave = !free;
          }
        }
      }
      if (!best) {
        if (c0 == FCls::GUARD && hasFlagOperand(*i0) &&
            redirectFlagOperands(k, b, seg[p], ix0, glive, width, opts))
          r.waFusedRedirects++;
        else {
          r.error(i0->getPC(), "Wa_1407528679: no flag usable for: " +
                                   fmt(m12, *i0));
          ok = false;
        }
        m_guarded.insert(i0);
        p++;
        continue;
      }
      int slotDw = -1;
      if (bestSave) {
        size_t lastIx = ixOf[*seg[bestEnd - 1]];
        slotDw = pickTempDw(glive, ix0, lastIx);
        if (slotDw < 0) {
          r.error(i0->getPC(), "Wa_1407528679: no flag is free across "
                               "control flow and no GRF dword is dead here "
                               "to save one: " + fmt(m12, *i0));
          ok = false;
          m_guarded.insert(i0);
          p++;
          continue;
        }
        m_tempSlots.insert({slotDw / 8, slotDw % 8});
        m_tempTaken.set(slotDw); // other temps of this run avoid it
      }
      std::vector<FAct> acts;
      bool allOnes = false;
      for (size_t q = p; q < bestEnd; q++) {
        Instruction &iq = **seg[q];
        FCls cq = cls(&iq);
        if (cq != FCls::GUARD && cq != FCls::SAVEF && cq != FCls::DSTT &&
            cq != FCls::SAVEFD && cq != FCls::PREDP)
          continue;
        int t = -1, t2 = -1;
        if (cq != FCls::GUARD) {
          size_t ixq = ixOf[&iq];
          t = pickTempDw(glive, ixq, ixq);
          if (t >= 0 && cq == FCls::SAVEFD) {
            m_tempTaken.set(t);
            t2 = pickTempDw(glive, ixq, ixq);
            m_tempTaken.reset(t);
          }
          if (t < 0 || (cq == FCls::SAVEFD && t2 < 0)) {
            r.error(iq.getPC(), "Wa_1407528679: no GRF dword is dead here "
                                "for a temporary: " + fmt(m12, iq));
            ok = false;
            m_guarded.insert(&iq);
            continue;
          }
          m_tempSlots.insert({t / 8, t % 8});
          if (t2 >= 0)
            m_tempSlots.insert({t2 / 8, t2 % 8});
        } else if (chStart(iq) != 0 || (int)iq.getExecSize() > width) {
          allOnes = true;
        }
        FAct act{seg[q], cq, t};
        act.tempDw2 = t2;
        acts.push_back(act);
      }
      if (!acts.empty()) {
        if (bestSave)
          r.waFusedSaves++;
        insertFusedEuGuard(k, b, acts, *best, width, allOnes, slotDw);
      }
      if (slotDw >= 0)
        m_tempTaken.reset(slotDw);
      // unhandled candidates inside [p, bestEnd) are revisited
      size_t q = p + 1;
      while (q < bestEnd && cls(*seg[q]) == FCls::NONE)
        q++;
      p = q;
    }
    return ok;
  }

  // REDIRECT: every flag is busy around a NoMask flag-operand instruction
  // (e.g. "(W) not (1) f1.0 f0.0" in SIMD32). Following IGC, borrow the fN
  // its flag operand lives in: save fN to a dword S, build the guard in fN,
  // let the instruction use S in place of fN, restore fN from S.
  bool redirectFlagOperands(Kernel &k, Block *b, InstList::iterator it,
                            size_t ix, const GrfLive &glive, int width,
                            const FlagOpt *opts) {
    Instruction &i = **it;
    const Operand *fo = nullptr;
    if (i.getOpSpec().supportsDestination() && isFlagOpnd(i.getDestination()))
      fo = &i.getDestination();
    for (unsigned s = 0; s < i.getSourceCount() && !fo; s++)
      if (isFlagOpnd(i.getSource(s)))
        fo = &i.getSource(s);
    int fn = fo->getDirRegRef().regNum & 1;
    const FlagOpt &o = opts[fn ? 4 : 5];
    RegRef nm;
    if (!predNameFor(o, i, nm))
      return false;
    int s = pickTempDw(glive, ix, ix);
    if (s < 0)
      return false;
    m_tempSlots.insert({s / 8, s % 8});
    bool allOnes = chStart(i) != 0 || (int)i.getExecSize() > width;
    std::vector<FAct> acts{{it, FCls::GUARD, -1}};
    m_redirectSlot = s;
    insertFusedEuGuard(k, b, acts, o, width, allOnes, s);
    m_redirectSlot = -1;
    r.waFusedSaves++;
    return true;
  }
  int m_redirectSlot = -1; // set while inserting a REDIRECT
  // (GRF reg, byte, flag bit it stands for), for the verifier; one GRF
  // dword may stand for different flags in different places
  std::set<std::tuple<int, int, int>> m_redirect;
  std::set<std::pair<int, int>> m_dstTemps; // (reg, byte) of DSTT temps

  // rewrite flag operands of i that lie in fN to the dword slot
  void rewriteFlagOperands(Instruction &i, int fn, int slotDw) {
    auto conv = [&](const Operand &o, RegRef &ref) {
      int ts = std::max(1, (int)TypeSizeInBitsWithDefault(o.getType(), 16) / 8);
      int fbyte = o.getDirRegRef().subRegNum * ts; // byte within fN
      int byte = (slotDw % 8) * 4 + fbyte;
      ref = RegRef((uint16_t)(slotDw / 8), (uint16_t)(byte / ts));
      m_redirect.insert({slotDw / 8, byte, 32 * fn + 8 * fbyte});
    };
    RegRef ref;
    if (i.getOpSpec().supportsDestination() && isFlagOpnd(i.getDestination()) &&
        (i.getDestination().getDirRegRef().regNum & 1) == fn) {
      const Operand &d = i.getDestination();
      conv(d, ref);
      DstModifier dm = d.getDstModifier();
      Region::Horz hz = d.getRegion().getHz();
      Type t = d.getType();
      i.setDirectDestination(dm, RegName::GRF_R, ref, hz, t);
    }
    for (unsigned s = 0; s < i.getSourceCount(); s++) {
      const Operand &o = i.getSource(s);
      if (!isFlagOpnd(o) || (o.getDirRegRef().regNum & 1) != fn)
        continue;
      conv(o, ref);
      SrcModifier sm = o.getSrcModifier();
      Region rg = o.getRegion();
      Type t = o.getType();
      i.setDirectSource((SourceIndex)s, sm, RegName::GRF_R, ref, rg, t);
    }
  }

  void insertFusedEuGuard(Kernel &k, Block *b, const std::vector<FAct> &acts,
                          const FlagOpt &f, int width, bool allOnes,
                          int slotDw) {
    bool save = slotDw >= 0;
    Type ft = f.wide ? Type::UD : Type::UW;
    PredCtrl any = width == 32   ? PredCtrl::ANY32H
                   : width == 16 ? PredCtrl::ANY16H
                                 : PredCtrl::ANY8H;
    PredCtrl gfn = allOnes ? PredCtrl::SEQ : any; // guard predicate function
    auto mov1 = [&]() {
      return k.createBasicInstruction(
          m12.lookupOpSpec(Op::MOV), Predication(), REGREF_ZERO_ZERO,
          ExecSize::SIMD1, ChannelOffset::M0, MaskCtrl::NOMASK,
          FlagModifier::NONE, InvalidFC::INVALID);
    };
    RegRef fref((uint16_t)f.reg.regNum,
                (uint16_t)(f.wide ? 0 : f.reg.subRegNum));
    // slot sub-register is in units of the moved type
    RegRef slot((uint16_t)(save ? slotDw / 8 : 0),
                (uint16_t)(save ? (slotDw % 8) * (f.wide ? 1 : 2) : 0));
    InstList::iterator first = acts.front().it;
    InstList::iterator endIt = std::next(acts.back().it);
    if (save) { // (W) mov (1) slot fW
      Instruction *m = mov1();
      m->setDirectDestination(DstModifier::NONE, RegName::GRF_R, slot,
                              Region::Horz::HZ_1, ft);
      m->setDirectSource(SourceIndex::SRC0, SrcModifier::NONE, RegName::ARF_F,
                         fref, Region::SRC010, ft);
      b->insertInstBefore(first, m);
    }
    { // (W) mov (1) fW 0
      Instruction *m = mov1();
      m->setDirectDestination(DstModifier::NONE, RegName::ARF_F, fref,
                              Region::Horz::HZ_1, ft);
      ImmVal zero;
      zero = (uint32_t)0;
      m->setImmediateSource(SourceIndex::SRC0, zero, ft);
      b->insertInstBefore(first, m);
    }
    for (int half = 0; half < width; half += 16) { // cmp (N) (eq)fW r0 r0
      Instruction *cmp = k.createBasicInstruction(
          m12.lookupOpSpec(Op::CMP), Predication(), f.reg,
          width == 8 ? ExecSize::SIMD8 : ExecSize::SIMD16,
          half ? ChannelOffset::M16 : ChannelOffset::M0, MaskCtrl::NORMAL,
          FlagModifier::EQ, InvalidFC::INVALID);
      cmp->setDirectDestination(DstModifier::NONE, RegName::ARF_NULL,
                                REGREF_ZERO_ZERO, Region::Horz::HZ_1,
                                Type::UW);
      for (SourceIndex s : {SourceIndex::SRC0, SourceIndex::SRC1})
        cmp->setDirectSource(s, SrcModifier::NONE, RegName::GRF_R,
                             REGREF_ZERO_ZERO, Region::SRC010, Type::UW);
      b->insertInstBefore(first, cmp);
    }
    if (allOnes) { // (W&fW.anyNh) mov (1) fW 0xffff[ffff]
      Instruction *m = mov1();
      m->setPredication(Predication(any, false));
      m->setFlagReg(f.reg);
      m->setDirectDestination(DstModifier::NONE, RegName::ARF_F, fref,
                              Region::Horz::HZ_1, ft);
      ImmVal ones;
      ones = (uint32_t)(f.wide ? 0xFFFFFFFFu : 0xFFFFu);
      m->setImmediateSource(SourceIndex::SRC0, ones, ft);
      b->insertInstBefore(first, m);
    }
    for (const FAct &a : acts) {
      Instruction &i = **a.it;
      InstList::iterator after = std::next(a.it);
      m_guarded.insert(&i);
      if (a.c == FCls::GUARD) {
        RegRef nm;
        predNameFor(f, i, nm);
        if (m_redirectSlot >= 0)
          rewriteFlagOperands(i, f.reg.regNum, m_redirectSlot);
        i.setPredication(Predication(gfn, false));
        i.setFlagReg(nm);
        r.waFusedGuarded++;
      } else if (a.c == FCls::SAVEF || a.c == FCls::SAVEFD) {
        // save each written 16-bit flag subregister to a word of the temp
        unsigned pm = subAny(
            bitRange(predBase(i) + chStart(i), (int)i.getExecSize()));
        int w = 0;
        for (int kk = 0; kk < 4; kk++) {
          if (!(pm & (1u << kk)))
            continue;
          RegRef fk((uint16_t)(kk / 2), (uint16_t)(kk % 2));
          RegRef tw((uint16_t)(a.tempDw / 8),
                    (uint16_t)((a.tempDw % 8) * 2 + w++));
          Instruction *sv = mov1(); // (W) mov (1) T.w:uw fk:uw
          sv->setDirectDestination(DstModifier::NONE, RegName::GRF_R, tw,
                                   Region::Horz::HZ_1, Type::UW);
          sv->setDirectSource(SourceIndex::SRC0, SrcModifier::NONE,
                              RegName::ARF_F, fk, Region::SRC010, Type::UW);
          b->insertInstBefore(a.it, sv);
          Instruction *rs = mov1(); // (W&~g) mov (1) fk:uw T.w:uw
          rs->setPredication(Predication(gfn, true));
          rs->setFlagReg(f.reg);
          rs->setDirectDestination(DstModifier::NONE, RegName::ARF_F, fk,
                                   Region::Horz::HZ_1, Type::UW);
          rs->setDirectSource(SourceIndex::SRC0, SrcModifier::NONE,
                              RegName::GRF_R, tw, Region::SRC010, Type::UW);
          b->insertInstBefore(after, rs);
        }
        r.waFusedSaveFlags++;
      } else if (a.c == FCls::PREDP) {
        // save each 16-bit subregister its predicate reads, kill it on the
        // off thread, restore it on the off thread after the instruction
        unsigned pm = subAny(predReadBits(i));
        bool inv = i.getPredication().inverse;
        int w = 0;
        for (int kk = 0; kk < 4; kk++) {
          if (!(pm & (1u << kk)))
            continue;
          RegRef fk((uint16_t)(kk / 2), (uint16_t)(kk % 2));
          RegRef tw((uint16_t)(a.tempDw / 8),
                    (uint16_t)((a.tempDw % 8) * 2 + w++));
          Instruction *sv = mov1(); // (W) mov (1) T.w:uw fk:uw
          sv->setDirectDestination(DstModifier::NONE, RegName::GRF_R, tw,
                                   Region::Horz::HZ_1, Type::UW);
          sv->setDirectSource(SourceIndex::SRC0, SrcModifier::NONE,
                              RegName::ARF_F, fk, Region::SRC010, Type::UW);
          b->insertInstBefore(a.it, sv);
          Instruction *kl = mov1(); // (W&~g) mov (1) fk:uw <all off>
          kl->setPredication(Predication(gfn, true));
          kl->setFlagReg(f.reg);
          kl->setDirectDestination(DstModifier::NONE, RegName::ARF_F, fk,
                                   Region::Horz::HZ_1, Type::UW);
          ImmVal kv;
          kv = (uint32_t)(inv ? 0xFFFFu : 0u);
          kl->setImmediateSource(SourceIndex::SRC0, kv, Type::UW);
          b->insertInstBefore(a.it, kl);
          Instruction *rs = mov1(); // (W&~g) mov (1) fk:uw T.w:uw
          rs->setPredication(Predication(gfn, true));
          rs->setFlagReg(f.reg);
          rs->setDirectDestination(DstModifier::NONE, RegName::ARF_F, fk,
                                   Region::Horz::HZ_1, Type::UW);
          rs->setDirectSource(SourceIndex::SRC0, SrcModifier::NONE,
                              RegName::GRF_R, tw, Region::SRC010, Type::UW);
          b->insertInstBefore(after, rs);
        }
        r.waFusedPredKills++;
      }
      if (a.c == FCls::DSTT || a.c == FCls::SAVEFD) {
        int tdw = a.c == FCls::SAVEFD ? a.tempDw2 : a.tempDw;
        const Operand &d0 = i.getDestination();
        const DstModifier dm = d0.getDstModifier();
        const RegRef dref = d0.getDirRegRef();
        const Region::Horz dhz = d0.getRegion().getHz();
        const Type dt = d0.getType();
        int ts = std::max(1, (int)TypeSizeInBits(dt) / 8);
        int byte = (tdw % 8) * 4;
        RegRef tr((uint16_t)(tdw / 8), (uint16_t)(byte / ts));
        i.setDirectDestination(dm, RegName::GRF_R, tr, Region::Horz::HZ_1, dt);
        m_dstTemps.insert({tdw / 8, byte});
        Instruction *mv = mov1(); // (W&g) mov (1) dst T
        mv->setPredication(Predication(gfn, false));
        mv->setFlagReg(f.reg);
        mv->setDirectDestination(DstModifier::NONE, RegName::GRF_R, dref, dhz,
                                 dt);
        mv->setDirectSource(SourceIndex::SRC0, SrcModifier::NONE,
                            RegName::GRF_R, tr, Region::SRC010, dt);
        b->insertInstBefore(after, mv);
        r.waFusedDstTemps++;
      }
    }
    if (save) { // (W) mov (1) fW slot
      Instruction *m = mov1();
      m->setDirectDestination(DstModifier::NONE, RegName::ARF_F, fref,
                              Region::Horz::HZ_1, ft);
      m->setDirectSource(SourceIndex::SRC0, SrcModifier::NONE, RegName::GRF_R,
                         slot, Region::SRC010, ft);
      b->insertInstBefore(endIt, m);
    }
    r.waFusedSegments++;
  }

  // Wa_1407528679 (EU fusion) statistics: NoMask sends at depth >= 1 (what
  // Mesa guards) and NoMask instructions at depth >= 2 (IGC's "nested
  // divergence"). The pass itself guards everything at depth >= 1.
  void countNoMaskSendsInControlFlow(Kernel &k) {
    CfDepth c = divergenceDepth(k);
    for (size_t ix = 0; ix < c.lin.size(); ix++) {
      const Instruction *i = c.lin[ix];
      if (i->getMaskCtrl() != MaskCtrl::NOMASK ||
          i->getOpSpec().isBranching() || i->is(Op::SYNC))
        continue;
      if (c.depth[ix] > 0 && i->getOpSpec().isAnySendFormat() &&
          !i->hasPredication())
        r.nomaskSendsInCF++;
      if (c.depth[ix] >= 2) {
        r.nomaskNested++;
        if (i->hasPredication())
          r.nomaskNestedPred++;
      }
    }
  }

  /////////////////////////////////////////////////////////////////////////
  // 5. workarounds after scoreboarding

  // Wa_14013672992: the EOT send always uses @1; move any token wait onto
  // a sync.nop in front of it. @1 also covers older in-order instructions
  // since TGL has a single in-order pipe.
  void waEotRegDist1(Kernel &k) {
    for (Block *b : k.getBlockList()) {
      InstList &il = b->getInstList();
      for (auto it = il.begin(); it != il.end(); ++it) {
        Instruction *i = *it;
        if (!i->hasInstOpt(InstOpt::EOT))
          continue;
        // The analyzer gives the EOT send an SBID like any send; nothing
        // can wait on it after the thread ends, so Mesa never sets one.
        moveTokenWaitToSync(k, b, it);
        i->setSWSB(SWSB(SWSB::DistType::REG_DIST, SWSB::TokenType::NOTOKEN,
                        1, 0));
        r.waEotSync++;
      }
    }
  }

  // put a token wait (.src/.dst) of *it on a sync.nop in front of it
  void moveTokenWaitToSync(Kernel &k, Block *b, InstList::iterator it) {
    SWSB sw = (*it)->getSWSB();
    if (!sw.hasToken() || sw.tokenType == SWSB::TokenType::SET)
      return;
    SWSB t(SWSB::DistType::NO_DIST, sw.tokenType, 0, sw.sbid);
    b->insertInstBefore(it, k.createSyncNopInstruction(t));
  }

  // Gfx12 does not track these ARFs in the scoreboard: an instruction that
  // names one explicitly needs RegDist @1 (this replaces Gen11's {Switch}),
  // and a cr0 write is followed by "sync.nop @1" (Mesa
  // generate_float_controls_mode and the header of brw_lower_scoreboard.cpp).
  static bool isUntrackedArf(const Operand &o) {
    if (o.getKind() != Operand::Kind::DIRECT &&
        o.getKind() != Operand::Kind::MACRO)
      return false;
    switch (o.getDirRegName()) {
    case RegName::ARF_SP:
    case RegName::ARF_SR:
    case RegName::ARF_CR:
    case RegName::ARF_IP:
    case RegName::ARF_TM:
    case RegName::ARF_DBG:
    case RegName::ARF_MME:
      return true;
    case RegName::ARF_ACC:
      return o.getDirRegRef().regNum >= 2;
    default:
      return false;
    }
  }

  void specialArfRegDist1(Kernel &k) {
    for (Block *b : k.getBlockList()) {
      InstList &il = b->getInstList();
      for (auto it = il.begin(); it != il.end(); ++it) {
        Instruction *i = *it;
        if (i->getOpSpec().isBranching() || i->is(Op::SYNC))
          continue;
        bool dstArf = i->getOpSpec().supportsDestination() &&
                      isUntrackedArf(i->getDestination());
        bool any = dstArf;
        for (unsigned s = 0; s < i->getSourceCount() && !any; s++)
          any = isUntrackedArf(i->getSource(s));
        if (!any)
          continue;
        SWSB sw = i->getSWSB();
        moveTokenWaitToSync(k, b, it);
        SWSB nsw(SWSB::DistType::REG_DIST, SWSB::TokenType::NOTOKEN, 1, 0);
        if (sw.tokenType == SWSB::TokenType::SET) { // keep our own SBID
          nsw.tokenType = sw.tokenType;
          nsw.sbid = sw.sbid;
        }
        i->setSWSB(nsw);
        r.arfRegDist1++;
        RegName d = dstArf ? i->getDestination().getDirRegName()
                           : RegName::INVALID;
        if (d == RegName::ARF_CR || d == RegName::ARF_SR ||
            d == RegName::ARF_DBG) {
          auto next = std::next(it);
          b->insertInstBefore(
              next, k.createSyncNopInstruction(SWSB(
                        SWSB::DistType::REG_DIST, SWSB::TokenType::NOTOKEN,
                        1, 0)));
          it = std::prev(next);
        }
      }
    }
  }

  // Wa_14014617373 (TGL): "When destination is accumulator with offset 0,
  // destination horizontal stride must be 1." Only a check: the translator
  // cannot change the region of an accumulator write.
  bool checkAccDstStride(Kernel &k) {
    bool ok = true;
    for (Block *b : k.getBlockList())
      for (Instruction *i : b->getInstList()) {
        if (!i->getOpSpec().supportsDestination())
          continue;
        const Operand &d = i->getDestination();
        if (d.getKind() == Operand::Kind::DIRECT &&
            d.getDirRegName() == RegName::ARF_ACC &&
            d.getDirRegRef().subRegNum == 0 &&
            d.getRegion().getHz() != Region::Horz::HZ_1) {
          r.error(i->getPC(), "Wa_14014617373: acc dst stride != 1: " +
                                  fmt(m12, *i));
          ok = false;
        }
      }
    return ok;
  }

  // XLAT_TEST_MUTATE_GUARD=n points the n-th guarded instruction at a
  // flag its guard sequence did not set. Never set in real use.
  void testMutateGuard(Kernel &k, int n) {
    for (Block *b : k.getBlockList())
      for (Instruction *i : b->getInstList())
        if (m_guarded.count(i) && n-- == 0) {
          RegRef f = i->getFlagReg();
          f.regNum ^= 1;
          i->setFlagReg(f);
          return;
        }
  }

  // XLAT_TEST_MUTATE_CF=kind:n breaks the n-th instance of one jmpi
  // conversion pattern. Never set in real use.
  //   jip   a converted goto's JIP moved to its UIP's successor block
  //   join  an inserted join replaced by a nop
  //   inv   a converted goto's predicate inversion flipped
  //   imm   the widening and selects the wrong bit
  //   keep  a converted goto turned back into "(W) jmpi UIP"
  void testMutateCf(Kernel &k, const char *spec) {
    std::string kind(spec);
    int n = 0;
    size_t c = kind.find(':');
    if (c != std::string::npos) {
      n = atoi(kind.c_str() + c + 1);
      kind.resize(c);
    }
    BlockList &bl = k.getBlockList();
    for (auto bit = bl.begin(); bit != bl.end(); ++bit) {
      InstList &il = (*bit)->getInstList();
      for (auto it = il.begin(); it != il.end(); ++it) {
        Instruction &i = **it;
        if (kind == "jip" && m_newGotos.count(&i) &&
            i.getSource(1).getTargetBlock() && n-- == 0) {
          // a block further on than the UIP join
          const Block *u = i.getSource(1).getTargetBlock();
          auto ub = std::find(bl.begin(), bl.end(), u);
          if (ub != bl.end() && std::next(ub) != bl.end())
            i.setLabelSource(SourceIndex::SRC0, *std::next(ub),
                             i.getOpSpec().implicitSrcType(0, false));
          return;
        }
        if (kind == "join" && m_newJoins.count(&i) && n-- == 0) {
          Instruction *nop = k.createNopInstruction();
          nop->setPC(i.getPC());
          *it = nop;
          return;
        }
        if (kind == "inv" && m_newGotos.count(&i) && i.hasPredication() &&
            n-- == 0) {
          Predication pr = i.getPredication();
          pr.inverse = !pr.inverse;
          i.setPredication(pr);
          return;
        }
        if (kind == "imm" && i.is(Op::AND) && i.getExecSize() == ExecSize::SIMD1 &&
            isFlagOpnd(i.getDestination()) &&
            i.getSource(1).getKind() == Operand::Kind::IMMEDIATE && n-- == 0) {
          ImmVal v = i.getSource(1).getImmediateValue();
          Type t = i.getSource(1).getType();
          v = (uint32_t)(v.u32 << 1);
          i.setImmediateSource(SourceIndex::SRC1, v, t);
          return;
        }
        if (kind == "keep" && m_newGotos.count(&i) && n-- == 0) {
          Instruction *jm = k.createBranchInstruction(
              m12.lookupOpSpec(Op::JMPI), Predication(), REGREF_ZERO_ZERO,
              ExecSize::SIMD1, ChannelOffset::M0, MaskCtrl::NOMASK,
              BranchCtrl::OFF);
          jm->setLabelSource(SourceIndex::SRC0,
                             const_cast<Block *>(i.getSource(1).getTargetBlock()),
                             jm->getOpSpec().implicitSrcType(0, false));
          jm->setPC(i.getPC());
          *it = jm;
          return;
        }
      }
    }
  }

  // XLAT_TEST_MUTATE_FUSED=kind:n breaks the n-th instance of one
  // Wa_1407528679 pattern. Never set in real use.
  //   inv   SAVEF restore predicated on the guard instead of its inverse
  //   dstt  DSTT result mov loses its guard predicate
  //   slot  a flag restore reads the next dword instead of its slot
  //   order a flag save moved after the instruction it protects
  //   pkill a PREDP kill sets the predicate to the wrong value (lets it run)
  //   pkillg a PREDP kill predicated on the guard instead of its inverse
  //   pkilld a PREDP kill removed
  void testMutateFused(Kernel &k, const char *spec) {
    std::string kind(spec);
    int n = 0;
    size_t c = kind.find(':');
    if (c != std::string::npos) {
      n = atoi(kind.c_str() + c + 1);
      kind.resize(c);
    }
    auto isMovFlagFromSlot = [&](const Instruction &i) {
      return i.is(Op::MOV) && isFlagOpnd(i.getDestination()) &&
             isTempSlot(i.getSource(0));
    };
    for (Block *b : k.getBlockList()) {
      InstList &il = b->getInstList();
      for (auto it = il.begin(); it != il.end(); ++it) {
        Instruction &i = **it;
        if ((kind == "pkill" || kind == "pkillg" || kind == "pkilld") &&
            isPredKill(i) && n-- == 0) {
          if (kind == "pkill") {
            ImmVal v;
            v = (uint32_t)(i.getSource(0).getImmediateValue().u64 ? 0u : 0xFFFFu);
            i.setImmediateSource(SourceIndex::SRC0, v, Type::UW);
          } else if (kind == "pkillg") {
            Predication pr = i.getPredication();
            pr.inverse = false;
            i.setPredication(pr);
          } else {
            il.erase(it);
          }
          return;
        }
        if (kind == "inv" && isMovFlagFromSlot(i) && i.hasPredication() &&
            n-- == 0) {
          Predication pr = i.getPredication();
          pr.inverse = false;
          i.setPredication(pr);
          return;
        }
        if (kind == "dstt" && i.is(Op::MOV) && i.hasPredication() &&
            i.getSource(0).getKind() == Operand::Kind::DIRECT &&
            isDstTemp(i.getSource(0)) && n-- == 0) {
          i.setPredication(Predication());
          return;
        }
        if (kind == "slot" && isMovFlagFromSlot(i) && n-- == 0) {
          const Operand &s0 = i.getSource(0);
          RegRef rr = s0.getDirRegRef();
          int ts = std::max(1, (int)TypeSizeInBits(s0.getType()) / 8);
          rr.subRegNum = (uint16_t)((rr.subRegNum * ts + 4) % 32 / ts);
          Region rg = s0.getRegion();
          Type t = s0.getType();
          i.setDirectSource(SourceIndex::SRC0, SrcModifier::NONE,
                            RegName::GRF_R, rr, rg, t);
          return;
        }
        if (kind == "order" && i.is(Op::MOV) &&
            isTempSlot(i.getDestination()) && isFlagOpnd(i.getSource(0)) &&
            !i.hasPredication() && n-- == 0) {
          auto nx = std::next(it);
          if (nx == il.end())
            return;
          il.erase(it);
          b->insertInstBefore(std::next(nx), &i);
          return;
        }
      }
    }
  }

  // XLAT_TEST_MUTATE=n deliberately corrupts the n-th instruction with a
  // GRF destination (bumps its register number) so we can check that the
  // step-7 verifier notices. Never set in real use.
  void testMutate(Kernel &k, int n) {
    for (Block *b : k.getBlockList())
      for (Instruction *i : b->getInstList()) {
        if (!i->getOpSpec().supportsDestination() ||
            i->getOpSpec().isAnySendFormat())
          continue;
        Operand &d = i->getDestination();
        if (d.getKind() != Operand::Kind::DIRECT ||
            d.getDirRegName() != RegName::GRF_R || n-- > 0)
          continue;
        RegRef rr = d.getDirRegRef();
        rr.regNum = (uint16_t)((rr.regNum + 1) % 127);
        i->setDirectDestination(d.getDstModifier(), RegName::GRF_R, rr,
                                d.getRegion().getHz(), d.getType());
        return;
      }
  }

  /////////////////////////////////////////////////////////////////////////
  // 7. translation validation: the re-decoded Gen12 kernel must match the
  // Gen11 original instruction for instruction, apart from what this
  // translator inserts on purpose (sync.nop/allrd/allwr, the Wa_14015360517
  // and Wa_14010017096 movs, fdiv expansions). This catches encoder or
  // translation slips that a rule validator cannot see.
  struct Lin {
    std::vector<const Instruction *> v;
    std::unordered_map<const Block *, int> start;
  };
  static Lin linearize(const Kernel &k) {
    Lin l;
    for (const Block *b : k.getBlockList()) {
      l.start[b] = (int)l.v.size();
      for (const Instruction *i : b->getInstList())
        l.v.push_back(i);
    }
    return l;
  }

  // Instructions control can never reach: whole blocks no branch or
  // fall-through enters, and the rest of a block after an unpredicated EOT
  // send or unpredicated jmpi. A reachable branch with a register target
  // (unknown destination) makes everything count as reachable.
  static std::vector<bool> unreachableInsts(const Lin &l) {
    size_t n = l.v.size();
    std::vector<bool> seen(n, false);
    std::vector<size_t> work{0};
    while (!work.empty()) {
      size_t x = work.back();
      work.pop_back();
      while (x < n && !seen[x]) {
        seen[x] = true;
        const Instruction &i = *l.v[x];
        bool branch = i.getOpSpec().isBranching();
        for (unsigned s = 0; s < i.getSourceCount(); s++) {
          const Operand &o = i.getSource(s);
          if (o.getKind() == Operand::Kind::LABEL) {
            auto it = l.start.find(o.getTargetBlock());
            if (it == l.start.end())
              return std::vector<bool>(n, false); // unknown target
            work.push_back((size_t)it->second);
          } else if (branch && o.getKind() != Operand::Kind::IMMEDIATE &&
                     !(o.getKind() == Operand::Kind::DIRECT &&
                       (o.getDirRegName() == RegName::ARF_NULL ||
                        o.getDirRegName() == RegName::ARF_IP))) {
            return std::vector<bool>(n, false); // register target
          }
        }
        bool stop = !i.hasPredication() &&
                    ((i.getOpSpec().isAnySendFormat() &&
                      i.hasInstOpt(InstOpt::EOT)) ||
                     i.is(Op::JMPI));
        if (stop)
          break;
        x++;
      }
    }
    std::vector<bool> dead(n);
    for (size_t x = 0; x < n; x++)
      dead[x] = !seen[x];
    return dead;
  }

  static std::string regionStr(const Region &rg) {
    return "<" + std::to_string((int)rg.getVt()) + ";" +
           std::to_string((int)rg.getWi()) + "," +
           std::to_string((int)rg.getHz()) + ">";
  }

  // "" if equal, else what differs
  static std::string opDiff(const Operand &a, const Operand &b,
                            bool cmpType, bool cmpRegion) {
    if (a.getKind() != b.getKind())
      return "operand kind";
    switch (a.getKind()) {
    case Operand::Kind::DIRECT:
    case Operand::Kind::MACRO:
      if (a.getDirRegName() != b.getDirRegName() ||
          a.getDirRegRef().regNum != b.getDirRegRef().regNum ||
          a.getDirRegRef().subRegNum != b.getDirRegRef().subRegNum)
        return "register";
      if (a.getKind() == Operand::Kind::MACRO &&
          a.getMathMacroExt() != b.getMathMacroExt())
        return "math macro";
      break;
    case Operand::Kind::INDIRECT:
      if (a.getIndAddrReg().subRegNum != b.getIndAddrReg().subRegNum ||
          a.getIndImmAddr() != b.getIndImmAddr())
        return "indirect address";
      break;
    case Operand::Kind::IMMEDIATE:
      if (a.getImmediateValue().u64 != b.getImmediateValue().u64)
        return "immediate";
      break;
    case Operand::Kind::LABEL:
      return ""; // compared separately
    default:
      break;
    }
    if (a.getDstModifier() != b.getDstModifier())
      return "dst modifier";
    if (a.getSrcModifier() != b.getSrcModifier())
      return "src modifier";
    if (cmpType && a.getType() != b.getType())
      return "type";
    if (cmpRegion && a.getKind() != Operand::Kind::IMMEDIATE) {
      const Region ra = a.getRegion(), rb = b.getRegion();
      bool ternary = ra.getWi() == Region::Width::WI_INVALID &&
                     rb.getWi() == Region::Width::WI_INVALID;
      if (ternary ? ternaryOffsets(ra) != ternaryOffsets(rb)
                  : (ra.getVt() != rb.getVt() || ra.getWi() != rb.getWi() ||
                     ra.getHz() != rb.getHz()))
        return "region " + regionStr(ra) + " vs " + regionStr(rb);
    }
    return "";
  }

  // Element offsets (in elements) of a ternary align1 src0/src1 <V;H> region
  // for 32 channels. Width is implicit ("GEN10 Regioning Rules for Align1
  // Ternary Operations", as in IGA's RegDeps): 1 when V=H=0, V when H=0,
  // else V/H. Used to compare a Gen11 region with its Gen12 re-encoding.
  static std::vector<int> ternaryOffsets(const Region &rg) {
    int v = rg.getVt() == Region::Vert::VT_INVALID ? -1 : (int)rg.getVt();
    int h = rg.getHz() == Region::Horz::HZ_INVALID ? -1 : (int)rg.getHz();
    if (v < 0 || h < 0)
      return {v, h};
    int w = v == 0 && h == 0 ? 1 : h == 0 ? v : v / h;
    std::vector<int> o;
    for (int c = 0; c < 32; c++)
      o.push_back(w ? (c / w) * v + (c % w) * h : 0);
    return o;
  }

  // Gen11 ternary align1 src0/src1 vertical strides are {0,2,4,8}, Gen12's
  // {0,1,4,8} (IGA: "XE_LP changes 2 to 1 in encoding"). Re-express a V=2
  // region with the same element offsets: <2;1> (packed) -> <1;0>,
  // <2;2> (stride 2) -> <4;2>. Anything else is returned unchanged (and the
  // encoder reports it).
  static Region ternaryRegionGen12(const Region &rg) {
    if (rg.getVt() != Region::Vert::VT_2 ||
        rg.getWi() != Region::Width::WI_INVALID)
      return rg;
    if (rg.getHz() == Region::Horz::HZ_1)
      return Region::SRC1X0;
    if (rg.getHz() == Region::Horz::HZ_2) {
      Region r = rg;
      r.set(Region::Vert::VT_4, Region::Width::WI_INVALID, Region::Horz::HZ_2);
      return r;
    }
    return rg;
  }

  bool isInsertedSync(const Instruction &i) {
    return i.is(Op::SYNC) && (i.getSyncFc() == SyncFC::NOP ||
                              i.getSyncFc() == SyncFC::ALLRD ||
                              i.getSyncFc() == SyncFC::ALLWR);
  }

  static bool isMovImmZeroTo(const Instruction &i, RegName rn) {
    return i.is(Op::MOV) && i.getMaskCtrl() == MaskCtrl::NOMASK &&
           i.getDestination().getKind() == Operand::Kind::DIRECT &&
           i.getDestination().getDirRegName() == rn &&
           i.getSource(0).getKind() == Operand::Kind::IMMEDIATE &&
           i.getSource(0).getImmediateValue().u64 == 0;
  }

  // next non-sync instruction index at or after j
  size_t nextReal(const Lin &b, size_t j) {
    while (j < b.v.size() && isInsertedSync(*b.v[j]))
      j++;
    return j;
  }

  static bool isR0Scalar(const Operand &o) {
    return o.getKind() == Operand::Kind::DIRECT &&
           o.getDirRegName() == RegName::GRF_R &&
           o.getDirRegRef().regNum == 0 && o.getDirRegRef().subRegNum == 0;
  }

  // guard sequence pieces (insertFusedEuGuard)
  static bool isAnyH(PredCtrl p) {
    return p == PredCtrl::ANY8H || p == PredCtrl::ANY16H ||
           p == PredCtrl::ANY32H;
  }
  // (the guard's sources are r0.0<0;1,0>; IGC's own emask cmp in the
  // program reads r0.0<8;8,1> and must not count as a guard piece)
  static bool isGuardCmp(const Instruction &i) {
    auto scalarR0 = [](const Operand &o) {
      Region rg = o.getRegion();
      return isR0Scalar(o) && rg.getVt() == Region::Vert::VT_0 &&
             (rg.getHz() == Region::Horz::HZ_0 ||
              rg.getWi() == Region::Width::WI_1);
    };
    return i.is(Op::CMP) && i.getFlagModifier() == FlagModifier::EQ &&
           !i.hasPredication() && i.getMaskCtrl() == MaskCtrl::NORMAL &&
           i.getDestination().isNull() && scalarR0(i.getSource(0)) &&
           scalarR0(i.getSource(1));
  }
  static bool isGuardAllOnes(const Instruction &i) {
    if (!i.is(Op::MOV) || i.getMaskCtrl() != MaskCtrl::NOMASK ||
        !isAnyH(i.getPredication().function) ||
        i.getPredication().inverse || !isFlagOpnd(i.getDestination()) ||
        i.getSource(0).getKind() != Operand::Kind::IMMEDIATE)
      return false;
    uint64_t v = i.getSource(0).getImmediateValue().u64;
    bool wide = i.getDestination().getType() == Type::UD;
    return v == (wide ? 0xFFFFFFFFull : 0xFFFFull);
  }

  // PREDP kill: "(W&~g) mov (1) fk:uw 0|0xffff" (the off thread's predicate
  // for a predicated NoMask instruction; insertFusedEuGuard)
  static bool isPredKill(const Instruction &i) {
    if (!i.is(Op::MOV) || i.getMaskCtrl() != MaskCtrl::NOMASK ||
        !i.hasPredication() || !i.getPredication().inverse ||
        i.getExecSize() != ExecSize::SIMD1 || !isFlagOpnd(i.getDestination()) ||
        i.getDestination().getType() != Type::UW ||
        i.getSource(0).getKind() != Operand::Kind::IMMEDIATE)
      return false;
    uint64_t v = i.getSource(0).getImmediateValue().u64 & 0xFFFFu;
    return v == 0 || v == 0xFFFFu;
  }

  // "(W) and (1) fT fP imm" widening a jmpi predicate (convertJmpi)
  // (the fused-EU pass may have guarded it: then it is predicated)
  static bool isWidenAnd(const Instruction &i) {
    return i.is(Op::AND) && i.getExecSize() == ExecSize::SIMD1 &&
           i.getMaskCtrl() == MaskCtrl::NOMASK &&
           isFlagOpnd(i.getDestination()) && isFlagOpnd(i.getSource(0)) &&
           i.getSource(1).getKind() == Operand::Kind::IMMEDIATE;
  }

  // a widening and whose flag dst the fused-EU pass redirected to a slot
  bool isWidenAndRedirected(const Instruction &i) const {
    return i.is(Op::AND) && i.getExecSize() == ExecSize::SIMD1 &&
           i.getMaskCtrl() == MaskCtrl::NOMASK && i.hasPredication() &&
           isTempSlot(i.getDestination()) && isFlagOpnd(i.getSource(0)) &&
           i.getSource(1).getKind() == Operand::Kind::IMMEDIATE;
  }

  // shapes of everything this translator inserts (see the wa* passes)
  bool isWaInserted(const Instruction &i) {
    if (m_cfW && isWidenAndRedirected(i))
      return true;
    if (isInsertedSync(i))
      return true;
    if (m_cfW && (i.is(Op::JOIN) || isWidenAnd(i)))
      return true;
    if (r.waFirstInst && isMovImmZeroTo(i, RegName::ARF_NULL))
      return true;
    if (r.waAccClear && isMovImmZeroTo(i, RegName::ARF_ACC))
      return true;
    if (!r.waFusedSegments)
      return false;
    if (isMovImmZeroTo(i, RegName::ARF_F) || isGuardCmp(i) ||
        isGuardAllOnes(i) || (r.waFusedPredKills && isPredKill(i)))
      return true;
    if (!m_tempSlots.empty() && i.is(Op::MOV) &&
        i.getMaskCtrl() == MaskCtrl::NOMASK) {
      const Operand &d = i.getDestination(), &s0 = i.getSource(0);
      auto isSlot = [&](const Operand &o) { return isTempSlot(o); };
      auto isFlag = [](const Operand &o) {
        return o.getKind() == Operand::Kind::DIRECT &&
               o.getDirRegName() == RegName::ARF_F;
      };
      if ((isSlot(d) && isFlag(s0)) || (isFlag(d) && isSlot(s0)))
        return true;
    }
    return false;
  }

  // skip inserted instructions at j unless one is the original x itself
  size_t skipInserted(const Lin &b, size_t j, const Instruction *x) {
    while (j < b.v.size() && isWaInserted(*b.v[j]) &&
           !(x && instDiff(*x, *b.v[j]).empty()))
      j++;
    return j;
  }

  // basic fields shared by every instruction kind
  std::string ctrlDiff(const Instruction &x, const Instruction &y) {
    if (x.getExecSize() != y.getExecSize())
      return "exec size";
    if (x.getChannelOffset() != y.getChannelOffset())
      return "channel offset";
    if (x.getMaskCtrl() != y.getMaskCtrl())
      return "mask ctrl";
    // Wa_1407528679 guard: NoMask instruction gains (fW.anyNh)
    // (anyNh, or plain in "all ones" mode); verifyGuards checks the flag
    PredCtrl pf = y.getPredication().function;
    bool guarded = !x.hasPredication() && x.getMaskCtrl() == MaskCtrl::NOMASK &&
                   !y.getPredication().inverse &&
                   (isAnyH(pf) || pf == PredCtrl::SEQ);
    if (!guarded &&
        (x.getPredication().function != y.getPredication().function ||
         x.getPredication().inverse != y.getPredication().inverse))
      return "predication";
    if (x.getFlagModifier() != y.getFlagModifier())
      return "flag modifier";
    if ((x.hasPredication() || x.hasFlagModifier()) &&
        (x.getFlagReg().regNum != y.getFlagReg().regNum ||
         x.getFlagReg().subRegNum != y.getFlagReg().subRegNum))
      return "flag register";
    for (InstOpt o : {InstOpt::ACCWREN, InstOpt::ATOMIC, InstOpt::EOT})
      if (x.hasInstOpt(o) != y.hasInstOpt(o))
        return "instruction option";
    return "";
  }

  std::string sendDiff(const Instruction &x, const Instruction &y) {
    bool sendc = x.is(Op::SENDC) || x.is(Op::SENDSC);
    if (!y.is(sendc ? Op::SENDC : Op::SEND))
      return "opcode";
    if (x.getSendFc() != SFID::A0REG && x.getSendFc() != y.getSendFc())
      return "SFID";
    SendDesc dx = x.getMsgDescriptor(), dy = y.getMsgDescriptor();
    if (dx.isImm() != dy.isImm() ||
        (dx.isImm() ? dx.imm != dy.imm
                    : dx.reg.subRegNum != dy.reg.subRegNum))
      return "msg descriptor";
    SendDesc ex = x.getExtMsgDescriptor(), ey = y.getExtMsgDescriptor();
    if (ex.isImm() != ey.isImm() ||
        (ex.isImm() ? (ex.imm & ~0x2Fu) != ey.imm
                    : ex.reg.subRegNum != ey.reg.subRegNum))
      return "ext msg descriptor";
    if (x.getDstLength() >= 0 && x.getDstLength() != y.getDstLength())
      return "dst length";
    if (x.getSrc0Length() >= 0 && x.getSrc0Length() != y.getSrc0Length())
      return "src0 length";
    if (x.getSrc1Length() >= 0 && x.getSrc1Length() != y.getSrc1Length())
      return "src1 length";
    std::string d;
    if (!(d = opDiff(x.getDestination(), y.getDestination(), false, false))
             .empty())
      return "dst " + d;
    if (!(d = opDiff(x.getSource(0), y.getSource(0), false, false)).empty())
      return "src0 " + d;
    bool binary = x.is(Op::SENDS) || x.is(Op::SENDSC);
    if (binary) {
      if (!(d = opDiff(x.getSource(1), y.getSource(1), false, false)).empty())
        return "src1 " + d;
    } else if (!y.getSource(1).isNull()) {
      return "src1 not null";
    }
    return "";
  }

  // "" if Gen12 instruction y is the faithful translation of Gen11 x
  // (fdiv expansions are matched separately)
  // opDiff that also accepts what Wa_1407528679 rewrites: a flag operand
  // redirected to its saved copy in a GRF (REDIRECT), and a dst moved to a
  // temp (DSTT; verifyEquivalent then checks the mov to the real dst)
  std::string opDiffX(const Operand &xo, const Operand &yo, bool cmpType,
                      bool cmpRegion, bool isDst) {
    // NF accumulator operand retyped to :f (retypeNfAcc); everything but the
    // type must match, and the new type must be exactly F
    if (isAccOpnd(xo) && xo.getType() == Type::NF) {
      if (!isAccOpnd(yo) || yo.getType() != Type::F)
        return "NF accumulator not retyped to :f";
      return opDiff(xo, yo, false, cmpRegion);
    }
    bool yGrf = yo.getKind() == Operand::Kind::DIRECT &&
                yo.getDirRegName() == RegName::GRF_R;
    if (yGrf && (isFlagOpnd(xo) ||
                 (isDst && xo.getKind() == Operand::Kind::DIRECT &&
                  xo.getDirRegName() == RegName::GRF_R))) {
      int ts = std::max(1, (int)TypeSizeInBitsWithDefault(yo.getType(), 32) / 8);
      std::pair<int, int> key{yo.getDirRegRef().regNum,
                              yo.getDirRegRef().subRegNum * ts};
      bool ok = false;
      if (isFlagOpnd(xo)) {
        uint64_t fb = flagOpndBits(xo, 1, isDst);
        ok = fb && m_redirect.count({key.first, key.second,
                                     __builtin_ctzll(fb)}) != 0;
      } else {
        ok = m_dstTemps.count(key) != 0;
      }
      if (ok) {
        if (xo.getType() != yo.getType())
          return "redirected type";
        if (xo.getDstModifier() != yo.getDstModifier() ||
            xo.getSrcModifier() != yo.getSrcModifier())
          return "redirected modifier";
        return "";
      }
    }
    return opDiff(xo, yo, cmpType, cmpRegion);
  }

  // the goto at b.v[j] that replaced predicated jmpi x reads either x's own
  // flag (then all W bits must be provably equal) or a flag that the
  // widening "and" right before it computed from x's flag bit
  std::string jmpiFlagDiff(const Instruction &x, const Lin &b, size_t j) {
    const Instruction &y = *b.v[j];
    int xbase = predBase(x), ybase = predBase(y);
    std::vector<bool> isStart(b.v.size() + 1, false);
    for (auto &kv : b.start)
      isStart[kv.second] = true;
    size_t k = j;
    const Operand *viaSlot = nullptr; // flag restored from this slot
    while (k-- > 0) {
      const Instruction &p = *b.v[k];
      if (isWidenAnd(p))
        break;
      if (viaSlot && isWidenAndRedirected(p) &&
          p.getDestination().getDirRegRef().regNum ==
              viaSlot->getDirRegRef().regNum &&
          p.getDestination().getDirRegRef().subRegNum ==
              viaSlot->getDirRegRef().subRegNum)
        break;
      if (!viaSlot && p.is(Op::MOV) && !p.hasPredication() &&
          isFlagOpnd(p.getDestination()) && isTempSlot(p.getSource(0)) &&
          (flagOpndBits(p.getDestination(), 1, true) &
           bitRange(ybase, m_cfW))) {
        viaSlot = &p.getSource(0); // REDIRECT: fN restored from the slot
        continue;
      }
      // the and's own guard may restore a borrowed flag right after it
      bool restore = p.is(Op::MOV) && isFlagOpnd(p.getDestination()) &&
                     isTempSlot(p.getSource(0)) &&
                     !(flagOpndBits(p.getDestination(), 1, true) &
                       bitRange(ybase, m_cfW));
      if (!isInsertedSync(p) && !restore)
        break;
    }
    bool widened =
        k != (size_t)-1 &&
        ((isWidenAnd(*b.v[k]) &&
          (flagOpndBits(b.v[k]->getDestination(), 1, true) &
           bitRange(ybase, m_cfW))) ||
         (viaSlot && isWidenAndRedirected(*b.v[k])));
    if (!widened) {
      if (ybase != xbase)
        return "goto flag differs and no widening and before it";
      std::function<bool(const Operand &)> slotTest =
          [this](const Operand &o) { return isTempSlot(o); };
      return flagBitsUniform(b.v, isStart, (int)j, xbase, m_cfW, true,
                             &slotTest) ||
                     flagBitsUniformCfg(b.v, b.start, (int)j, xbase, m_cfW, true)
                 ? ""
                 : "goto reads the jmpi flag, but its bits are not uniform";
    }
    const Instruction &w = *b.v[k];
    uint64_t dst = viaSlot ? bitRange(ybase - ybase % 32, 32)
                           : flagOpndBits(w.getDestination(), 1, true);
    uint64_t src = flagOpndBits(w.getSource(0), 1, false);
    uint64_t imm = w.getSource(1).getImmediateValue().u64;
    int sb = __builtin_ctzll(src);
    if (!(dst & bitRange(ybase, m_cfW)) || bitRange(ybase, m_cfW) & ~dst)
      return "widening and does not cover the goto predicate";
    if (sb > xbase || xbase - sb >= 64 || imm != (1ull << (xbase - sb)))
      return "widening and does not select the jmpi flag bit";
    return "";
  }

  bool isDstTemp(const Operand &o) const {
    if (o.getKind() != Operand::Kind::DIRECT ||
        o.getDirRegName() != RegName::GRF_R)
      return false;
    int ts = std::max(1, (int)TypeSizeInBitsWithDefault(o.getType(), 32) / 8);
    return m_dstTemps.count(
               {o.getDirRegRef().regNum, o.getDirRegRef().subRegNum * ts}) != 0;
  }

  // a gen11 jmpi must have become "[(Pw.anyWh)] goto (W|M0)" (convertJmpi);
  // the flag and the targets are checked in verifyEquivalent
  std::string jmpiGotoDiff(const Instruction &x, const Instruction &y) {
    if (!y.is(Op::GOTO))
      return "opcode";
    if ((int)y.getExecSize() != m_cfW ||
        y.getChannelOffset() != ChannelOffset::M0 ||
        y.getMaskCtrl() != MaskCtrl::NORMAL)
      return "goto exec size / mask";
    if (!x.hasPredication())
      return y.hasPredication() ? "goto predicated" : "";
    PredCtrl anyW = m_cfW == 32   ? PredCtrl::ANY32H
                    : m_cfW == 16 ? PredCtrl::ANY16H
                                  : PredCtrl::ANY8H;
    if (!y.hasPredication() || y.getPredication().function != anyW ||
        y.getPredication().inverse != x.getPredication().inverse)
      return "goto predicate";
    return "";
  }

  std::string instDiff(const Instruction &x, const Instruction &y) {
    std::string d;
    if (x.is(Op::JMPI))
      return jmpiGotoDiff(x, y);
    if (x.getOpSpec().isAnySendFormat()) {
      d = sendDiff(x, y);
      if (d.empty())
        d = ctrlDiff(x, y);
    } else if (x.is(Op::WAIT)) {
      if (!y.is(Op::SYNC) || y.getSyncFc() != SyncFC::BAR)
        d = "wait -> sync.bar";
    } else if (x.getOp() != y.getOp()) {
      d = "opcode";
    } else if (!(d = ctrlDiff(x, y)).empty()) {
    } else if (x.getOpSpec().isBranching()) {
      if (x.getBranchCtrl() != y.getBranchCtrl())
        d = "branch ctrl";
    } else {
      if (x.getSubfunction().bits != y.getSubfunction().bits)
        d = "subfunction";
      else if (x.getOpSpec().supportsDestination() &&
               !(d = opDiffX(x.getDestination(), y.getDestination(), true,
                             true, true))
                    .empty())
        d = "dst " + d;
      else if (x.getSourceCount() != y.getSourceCount())
        d = "source count";
      else
        for (unsigned s = 0; s < x.getSourceCount() && d.empty(); s++) {
          bool region = x.getExecSize() != ExecSize::SIMD1;
          d = opDiffX(x.getSource(s), y.getSource(s), true, region, false);
          if (!d.empty())
            d = "src" + std::to_string(s) + " " + d;
        }
    }
    return d;
  }

  void verifyEquivalent(const Kernel &k11, const Kernel &kv) {
    Lin a = linearize(k11), b = linearize(kv);
    std::vector<int> b2a(b.v.size(), -1);
    std::vector<size_t> extraGuard; // DSTT movs
    int fails = 0;
    auto fail = [&](size_t ia, size_t jb, const std::string &what) {
      if (++fails > 10)
        return;
      r.error(a.v[ia]->getPC(),
              "verify: " + what + " | gen11: " + fmt(m11, *a.v[ia]) +
                  " | gen12: " +
                  (jb < b.v.size() ? fmt(m12, *b.v[jb]) : "<end>"));
    };
    size_t j = 0;
    std::vector<bool> deadA = unreachableInsts(a);
    int deadCount = 0;
    for (bool d : deadA)
      deadCount += d;
    if (deadCount != r.deadDropped)
      r.error(0, "verify: translator dropped " + std::to_string(r.deadDropped) +
                     " instructions, " + std::to_string(deadCount) +
                     " are unreachable");
    for (const Instruction *y : b.v) {
      bool nf = y->getOpSpec().supportsDestination() &&
                y->getDestination().getType() == Type::NF;
      for (unsigned s = 0; s < y->getSourceCount(); s++)
        nf |= y->getSource(s).getType() == Type::NF;
      if (nf)
        r.error(y->getPC(), "verify: NF type in gen12 output: " + fmt(m12, *y));
    }
    for (size_t ia = 0; ia < a.v.size() && fails <= 10; ia++) {
      const Instruction &x = *a.v[ia];
      if (deadA[ia])
        continue; // unreachable: not emitted
      bool isFdiv = x.is(Op::MATH) && x.getMathFc() == MathFC::FDIV;
      bool isPow = x.is(Op::MATH) && x.getMathFc() == MathFC::POW;
      j = skipInserted(b, j, isFdiv || isPow ? nullptr : &x);
      if (j >= b.v.size()) {
        fail(ia, j, "gen12 kernel ends early");
        break;
      }
      const Instruction &y = *b.v[j];
      std::string d;

      if (isFdiv) {
        size_t jm = skipInserted(b, j + 1, nullptr);
        if (jm >= b.v.size()) {
          fail(ia, j, "fdiv expansion truncated");
          break;
        }
        const Instruction &mul = *b.v[jm];
        if (!y.is(Op::MATH) || y.getMathFc() != MathFC::INV ||
            !mul.is(Op::MUL))
          d = "fdiv expansion shape";
        else if (!(d = ctrlDiff(x, y)).empty() || !(d = ctrlDiff(x, mul)).empty())
          ;
        else if (!(d = opDiff(x.getDestination(), mul.getDestination(),
                              true, true)).empty())
          d = "fdiv dst " + d;
        else if (!(d = opDiff(x.getSource(0), mul.getSource(0), true, true))
                      .empty())
          d = "fdiv src0 " + d;
        else if (!(d = opDiff(x.getSource(1), y.getSource(0), true, true))
                      .empty())
          d = "fdiv src1 " + d;
        else if (y.getDestination().getDirRegRef().regNum !=
                     mul.getSource(1).getDirRegRef().regNum ||
                 y.getDestination().getDirRegRef().subRegNum !=
                     mul.getSource(1).getDirRegRef().subRegNum ||
                 y.getDestination().getType() != mul.getSource(1).getType())
          d = "fdiv temp";
        else if (overlaps(y.getDestination(), x.getSource(0),
                          (int)x.getExecSize()))
          d = "fdiv temp overlaps src0"; // inv would clobber a before mul reads it
        else if (!sameGrfRange(y.getDestination(), x.getDestination()) &&
                 (opndDw(y.getDestination(), (int)x.getExecSize(), true) &
                  liveAfter11(x)).any())
          d = "fdiv temp clobbers a live value";
        if (!d.empty())
          fail(ia, j, d);
        b2a[j] = b2a[jm] = (int)ia;
        j = jm + 1;
        continue;
      }

      if (isPow) { // math.log t a ; mul t t b ; math.exp d t
        size_t jm = skipInserted(b, j + 1, nullptr);
        size_t je = jm < b.v.size() ? skipInserted(b, jm + 1, nullptr) : jm;
        if (je >= b.v.size()) {
          fail(ia, j, "pow expansion truncated");
          break;
        }
        const Instruction &mul = *b.v[jm], &ex = *b.v[je];
        auto reg = [](const Operand &o) {
          return (int)o.getDirRegRef().regNum * 64 + o.getDirRegRef().subRegNum;
        };
        auto isTmp = [&](const Operand &o) {
          return o.getKind() == Operand::Kind::DIRECT &&
                 o.getDirRegName() == RegName::GRF_R && o.getType() == Type::F &&
                 o.getDstModifier() == DstModifier::NONE &&
                 o.getSrcModifier() == SrcModifier::NONE;
        };
        if (!y.is(Op::MATH) || y.getMathFc() != MathFC::LOG ||
            !mul.is(Op::MUL) || !ex.is(Op::MATH) ||
            ex.getMathFc() != MathFC::EXP)
          d = "pow expansion shape";
        else if (!(d = ctrlDiff(x, y)).empty() ||
                 !(d = ctrlDiff(x, mul)).empty() ||
                 !(d = ctrlDiff(x, ex)).empty())
          ;
        else if (!(d = opDiff(x.getDestination(), ex.getDestination(), true,
                              true)).empty())
          d = "pow dst " + d;
        else if (!(d = opDiff(x.getSource(0), y.getSource(0), true, true))
                      .empty())
          d = "pow src0 " + d;
        else if (!(d = opDiff(x.getSource(1), mul.getSource(1), true, true))
                      .empty())
          d = "pow src1 " + d;
        else if (!isTmp(y.getDestination()) || !isTmp(mul.getDestination()) ||
                 !isTmp(mul.getSource(0)) || !isTmp(ex.getSource(0)) ||
                 reg(y.getDestination()) != reg(mul.getSource(0)) ||
                 reg(mul.getDestination()) != reg(mul.getSource(0)) ||
                 reg(ex.getSource(0)) != reg(mul.getDestination()))
          d = "pow temp";
        else if (overlaps(mul.getDestination(), x.getSource(1),
                          (int)x.getExecSize()))
          d = "pow temp overlaps src1";
        else if (!sameGrfRange(y.getDestination(), x.getDestination()) &&
                 (opndDw(y.getDestination(), (int)x.getExecSize(), true) &
                  liveAfter11(x)).any())
          d = "pow temp clobbers a live value";
        if (!d.empty())
          fail(ia, j, d);
        b2a[j] = b2a[jm] = b2a[je] = (int)ia;
        j = je + 1;
        continue;
      }

      d = instDiff(x, y);
      if (d.empty() && x.is(Op::JMPI) && x.hasPredication())
        d = jmpiFlagDiff(x, b, j);
      if (!d.empty())
        fail(ia, j, d);
      b2a[j] = (int)ia;
      j = j + 1;
      if (d.empty() && y.getOpSpec().supportsDestination() &&
          isDstTemp(y.getDestination()) &&
          !opDiff(x.getDestination(), y.getDestination(), true, true)
               .empty()) {
        // DSTT: "(W&g) mov (1) dst T" must follow
        size_t jm = j;
        while (jm < b.v.size() &&
               (isInsertedSync(*b.v[jm]) ||
                (b.v[jm]->is(Op::MOV) &&
                 isFlagOpnd(b.v[jm]->getDestination()) &&
                 isTempSlot(b.v[jm]->getSource(0)))))
          jm++; // syncs and SAVEFD flag restores
        const Instruction *mv = jm < b.v.size() ? b.v[jm] : nullptr;
        if (!mv || !mv->is(Op::MOV) || mv->getMaskCtrl() != MaskCtrl::NOMASK ||
            mv->getExecSize() != ExecSize::SIMD1 || !mv->hasPredication() ||
            mv->getPredication().inverse ||
            !opDiff(y.getDestination(), mv->getSource(0), true, false)
                 .empty() ||
            !opDiff(x.getDestination(), mv->getDestination(), true, true)
                 .empty()) {
          fail(ia, jm, "dst temp without its guarded mov to the real dst");
        } else {
          b2a[jm] = (int)ia;
          extraGuard.push_back(jm);
          j = jm + 1;
        }
      }
    }
    for (j = skipInserted(b, j, nullptr); j < b.v.size();
         j = skipInserted(b, j + 1, nullptr))
      if (fails <= 10)
        r.error(b.v[j]->getPC(),
                "verify: extra gen12 instruction: " + fmt(m12, *b.v[j]));

    // branch and label targets must land on the same original instruction
    auto targetA = [&](const Operand &o) -> int {
      auto it = a.start.find(o.getTargetBlock());
      return it == a.start.end() ? -2 : it->second;
    };
    auto targetB = [&](const Operand &o) -> int {
      auto it = b.start.find(o.getTargetBlock());
      if (it == b.start.end())
        return -2;
      for (size_t k = it->second; k < b.v.size(); k++)
        if (b2a[k] >= 0)
          return b2a[k];
      return (int)a.v.size(); // end of program
    };
    for (size_t jb = 0; jb < b.v.size(); jb++) {
      if (b2a[jb] < 0)
        continue;
      const Instruction &x = *a.v[b2a[jb]], &y = *b.v[jb];
      std::vector<int> ta, tb;
      for (unsigned s = 0; s < x.getSourceCount(); s++)
        if (x.getSource(s).getKind() == Operand::Kind::LABEL)
          ta.push_back(targetA(x.getSource(s)));
      for (unsigned s = 0; s < y.getSourceCount(); s++)
        if (y.getSource(s).getKind() == Operand::Kind::LABEL)
          tb.push_back(targetB(y.getSource(s)));
      bool okT = ta == tb;
      if (!okT && x.is(Op::JMPI) && ta.size() == 1 && tb.size() == 2)
        okT = tb[1] == ta[0]; // goto UIP = jmpi target; JIP checked below
      if (!okT && isStructCf(x) && ta.size() == tb.size() && !ta.empty()) {
        // a JIP moved earlier onto a join convertJmpi inserted
        bool rest = std::equal(ta.begin() + 1, ta.end(), tb.begin() + 1);
        auto it = b.start.find(y.getSource(0).getTargetBlock());
        size_t jp = it == b.start.end() ? b.v.size() : (size_t)it->second;
        okT = rest && jp < b.v.size() && b.v[jp]->is(Op::JOIN) &&
              b2a[jp] < 0 && tb[0] <= ta[0];
      }
      if (!okT && fails++ <= 10)
        r.error(x.getPC(), "verify: branch target | gen11: " + fmt(m11, x) +
                               " | gen12: " + fmt(m12, y));
    }
    fails += verifyCf(const_cast<Kernel &>(kv), b, b2a);
    fails += verifyGuards(a, b, b2a, extraGuard);
    if (fails > 10)
      r.error(0, "verify: " + std::to_string(fails) + " mismatches total");
    r.verified = fails == 0;
  }

  // Control flow of the Gen12 output (convertJmpi), checked on the
  // re-decoded kernel: no jmpi is left (PRM vol02a restriction under EU
  // fusion); a forward goto that convertJmpi made parks at a join; a
  // backward goto has BranchCtrl and a join right after it; and no "no
  // channel active" jump passes a parking point (jipViolations, which holds
  // for every one of Apple's original kernels).
  int verifyCf(Kernel &kv, const Lin &b, const std::vector<int> &b2a) {
    int fails = 0;
    auto bad = [&](size_t jb, const std::string &what) {
      if (++fails <= 10)
        r.error(b.v[jb]->getPC(),
                "verify: control flow: " + what + " | " + fmt(m12, *b.v[jb]));
    };
    LinK L = linK(kv);
    for (int x = 0; x < (int)L.v.size(); x++) {
      const Instruction &i = *L.v[x];
      if (i.is(Op::JMPI) && m_cfW) {
        bad(x, "jmpi left under EU fusion");
        continue;
      }
      if (!i.is(Op::GOTO))
        continue;
      int u = lblPos(L, i, 1);
      bool fromJmpi = b2a[x] >= 0 && m_cfW; // decided by verifyEquivalent
      if (u > x) {
        if (i.getBranchCtrl() != BranchCtrl::OFF)
          bad(x, "forward goto with BranchCtrl");
        if (fromJmpi && !(u < (int)L.v.size() && L.v[u]->is(Op::JOIN)))
          bad(x, "goto does not park at a join");
      } else {
        if (i.getBranchCtrl() != BranchCtrl::ON)
          bad(x, "backward goto without BranchCtrl");
        if (!(x + 1 < (int)L.v.size() && L.v[x + 1]->is(Op::JOIN)))
          bad(x, "backward goto not followed by a join");
        else if (lblPos(L, i, 0) != x + 1)
          bad(x, "backward goto JIP is not its fall-through join");
      }
    }
    for (auto &v : jipViolations(L))
      bad(v.first, "jump passes parking point at index " +
                       std::to_string(v.second));
    return fails;
  }

  // Wa_1407528679 soundness, on the re-decoded Gen12 kernel:
  //  - every guarded instruction (an original unpredicated NoMask one, now
  //    predicated; a DSTT result mov; a SAVEF restore) gets its predicate
  //    from a complete guard sequence in the same branch-free stretch:
  //    "mov fW 0" (covering the bits it reads), masked guard cmps covering
  //    the dispatch width, optionally the all-ones mov; nothing else writes
  //    those flag bits in between;
  //  - every flag save "mov slot fX" has a restore "mov fX slot" from the
  //    same slot in the same stretch. Unpredicated restore (run save): in
  //    between, fX is written only by guard pieces and redirected guarded
  //    instructions. Restore predicated on the inverted guard (SAVEF): in
  //    between, exactly one original NoMask instruction writes fX.
  int verifyGuards(const Lin &a, const Lin &b, const std::vector<int> &b2a,
                   const std::vector<size_t> &extra) {
    int fails = 0;
    auto bad = [&](size_t jb, const std::string &what) {
      if (++fails <= 10)
        r.error(b.v[jb]->getPC(),
                "verify: guard: " + what + " | " + fmt(m12, *b.v[jb]));
    };
    auto isGuarded = [&](size_t jb) {
      if (b2a[jb] < 0)
        return false;
      const Instruction &x = *a.v[b2a[jb]], &y = *b.v[jb];
      return !x.hasPredication() && x.getMaskCtrl() == MaskCtrl::NOMASK &&
             y.hasPredication();
    };
    std::set<size_t> extraSet(extra.begin(), extra.end());
    auto writeBits = [](const Instruction &i) -> uint64_t {
      uint64_t w = 0;
      if (writesCondFlag(i))
        w |= bitRange(predBase(i) + chStart(i), (int)i.getExecSize());
      if (i.getOpSpec().supportsDestination() &&
          isFlagOpnd(i.getDestination()))
        w |= flagOpndBits(i.getDestination(), (int)i.getExecSize(), true);
      return w;
    };
    auto sameSlot = [](const Operand &p, const Operand &q) {
      return p.getKind() == Operand::Kind::DIRECT &&
             q.getKind() == Operand::Kind::DIRECT &&
             p.getDirRegName() == RegName::GRF_R &&
             q.getDirRegName() == RegName::GRF_R &&
             p.getDirRegRef().regNum == q.getDirRegRef().regNum &&
             p.getDirRegRef().subRegNum == q.getDirRegRef().subRegNum &&
             p.getType() == q.getType();
    };
    auto isGuardPiece = [&](const Instruction &w) {
      return isGuardCmp(w) || isGuardAllOnes(w) ||
             isMovImmZeroTo(w, RegName::ARF_F);
    };

    // flag saves and their restores
    std::vector<size_t> checks;
    for (size_t jb = 0; jb < b.v.size(); jb++) {
      const Instruction &sv = *b.v[jb];
      if (!(sv.is(Op::MOV) && isTempSlot(sv.getDestination()) &&
            isFlagOpnd(sv.getSource(0)) && !sv.hasPredication()))
        continue;
      uint64_t fbits =
          flagOpndBits(sv.getSource(0), (int)sv.getExecSize(), false);
      size_t k = jb + 1, rs = b.v.size();
      for (; k < b.v.size(); k++) {
        const Instruction &w = *b.v[k];
        if (w.is(Op::MOV) && isFlagOpnd(w.getDestination()) &&
            sameSlot(w.getSource(0), sv.getDestination()) &&
            flagOpndBits(w.getDestination(), 1, true) == fbits) {
          rs = k;
          break;
        }
        if (w.getOpSpec().isBranching())
          break;
      }
      if (rs == b.v.size()) {
        bad(jb, "flag save without restore in the same stretch");
        continue;
      }
      // the saved value must be the program's: walking back, the first
      // write to these flag bits must not be a guard piece
      for (size_t kb = jb; kb-- > 0;) {
        const Instruction &w = *b.v[kb];
        if (w.getOpSpec().isBranching())
          break;
        if (!(writeBits(w) & fbits))
          continue;
        if (isGuardPiece(w))
          bad(jb, "flag saved after the guard overwrote it: " + fmt(m12, w));
        break;
      }
      // the slot must hold the saved value until the restore
      {
        const Operand &so = sv.getDestination();
        int sts = std::max(1, (int)TypeSizeInBits(so.getType()) / 8);
        int sreg = so.getDirRegRef().regNum,
            sb0 = so.getDirRegRef().subRegNum * sts;
        for (size_t kk = jb + 1; kk < rs; kk++) {
          const Instruction &w = *b.v[kk];
          if (!w.getOpSpec().supportsDestination())
            continue;
          const Operand &d = w.getDestination();
          bool hit = false;
          if (d.getKind() == Operand::Kind::INDIRECT) {
            hit = true;
          } else if (d.getKind() == Operand::Kind::DIRECT &&
                     d.getDirRegName() == RegName::GRF_R) {
            std::bitset<NUM_DW * 4> by;
            if (!operandBytes(d, (int)w.getExecSize(), true, by))
              hit = true;
            else
              for (int q = 0; q < sts && !hit; q++)
                hit = by[sreg * 32 + sb0 + q];
          } else if (w.getOpSpec().isAnySendFormat() &&
                     d.getKind() == Operand::Kind::DIRECT &&
                     d.getDirRegName() == RegName::GRF_R) {
            hit = true;
          }
          if (!hit)
            continue;
          // REDIRECT: the guarded instruction writes its flag result there
          if (isGuarded(kk) && b2a[kk] >= 0 &&
              isFlagOpnd(a.v[b2a[kk]]->getDestination()))
            continue;
          if (b2a[kk] < 0 && isWidenAndRedirected(w))
            continue;
          bad(jb, "save slot overwritten before the restore: " +
                      fmt(m12, w));
          break;
        }
      }
      const Instruction &rw = *b.v[rs];
      bool saveF = rw.hasPredication();
      if (saveF && !rw.getPredication().inverse) {
        bad(rs, "flag restore predicated on the guard, not its inverse");
        continue;
      }
      int writers = 0;
      for (k = jb + 1; k < rs; k++) {
        const Instruction &w = *b.v[k];
        if (!(writeBits(w) & fbits))
          continue;
        if (!saveF && (isGuardPiece(w) || isGuarded(k)))
          continue;
        if (saveF && b2a[k] >= 0 && w.getMaskCtrl() == MaskCtrl::NOMASK &&
            ++writers == 1)
          continue;
        // PREDP: the inserted kill is the one write the save protects
        if (saveF && b2a[k] < 0 && isPredKill(w) && ++writers == 1)
          continue;
        bad(jb, "saved flag written between save and restore: " +
                    fmt(m12, w));
        break;
      }
      if (saveF) {
        if (writers != 1)
          bad(jb, "flag save/restore without the instruction it protects");
        checks.push_back(rs);
      }
    }

    // PREDP: every kill's predicate comes from a guard sequence (checked
    // below with the rest); every predicated NoMask instruction that reads a
    // killed flag reads ONLY bits whose latest writers are kills setting
    // "all off" for its own inversion, with nothing else in between.
    std::set<size_t> protectedBy;
    for (size_t jk = 0; jk < b.v.size(); jk++) {
      if (b2a[jk] >= 0 || !isPredKill(*b.v[jk]))
        continue;
      checks.push_back(jk);
      uint64_t kb = writeBits(*b.v[jk]);
      size_t k = jk + 1;
      for (; k < b.v.size(); k++) {
        const Instruction &w = *b.v[k];
        if (w.getOpSpec().isBranching())
          break;
        if ((flagTouchBits(w) & kb) && !(b2a[k] < 0 && isPredKill(w)))
          break;
      }
      if (k == b.v.size() || b.v[k]->getOpSpec().isBranching() ||
          !(predReadBits(*b.v[k]) & kb) || writeBits(*b.v[k]) & kb) {
        bad(jk, "predicate kill not followed by the instruction it protects");
        continue;
      }
      protectedBy.insert(k);
    }
    for (size_t jy : protectedBy) {
      const Instruction &y = *b.v[jy];
      if (b2a[jy] < 0 || y.getMaskCtrl() != MaskCtrl::NOMASK ||
          !y.hasPredication()) {
        bad(jy, "predicate kill protects something other than a predicated "
                "NoMask original");
        continue;
      }
      uint64_t want = y.getPredication().inverse ? 0xFFFFu : 0u;
      uint64_t need = predReadBits(y);
      for (size_t kb = jy; kb-- > 0 && need;) {
        const Instruction &w = *b.v[kb];
        if (w.getOpSpec().isBranching())
          break;
        uint64_t wb = writeBits(w) & need;
        if (!wb)
          continue;
        if (b2a[kb] < 0 && isPredKill(w) &&
            (w.getSource(0).getImmediateValue().u64 & 0xFFFFu) == want) {
          need &= ~wb;
          continue;
        }
        bad(jy, "predicate written after its kill, or a kill with the wrong "
                "value: " + fmt(m12, w));
        need = 0;
        break;
      }
      if (need)
        bad(jy, "predicate kills do not cover every predicate bit");
    }
    for (size_t jb = 0; jb < b.v.size(); jb++)
      if (isGuarded(jb) || extraSet.count(jb) ||
          (b2a[jb] < 0 && b.v[jb]->hasPredication() &&
           (isWidenAnd(*b.v[jb]) || isWidenAndRedirected(*b.v[jb]))))
        checks.push_back(jb);
    for (size_t jb : checks) {
      const Instruction &y = *b.v[jb];
      if (!y.hasPredication()) {
        bad(jb, "expected a guard predicate");
        continue;
      }
      bool seqMode = y.getPredication().function == PredCtrl::SEQ;
      uint64_t need = predReadBits(y);
      bool sawAllOnes = false, sawZero = false;
      uint64_t cmpBits = 0;
      size_t k = jb;
      while (k-- > 0) {
        const Instruction &w = *b.v[k];
        if (w.getOpSpec().isBranching()) {
          bad(jb, "guard sequence crosses a branch");
          break;
        }
        uint64_t wb = writeBits(w);
        if (!(wb & need))
          continue;
        if (isGuardAllOnes(w) && seqMode && !sawAllOnes && !cmpBits) {
          if ((wb & need) != need) {
            bad(jb, "all-ones mov does not cover the predicate");
            break;
          }
          sawAllOnes = true;
          need = predReadBits(w); // now the anyNh it was predicated on
          continue;
        }
        if (isGuardCmp(w) && (!seqMode || sawAllOnes)) {
          cmpBits |= wb;
          continue;
        }
        if (isMovImmZeroTo(w, RegName::ARF_F) && !w.hasPredication() &&
            cmpBits) {
          if ((wb & need) != need)
            bad(jb, "mov 0 does not cover the guard flag");
          else if ((cmpBits & need) != need)
            bad(jb, "guard cmps do not cover the predicate bits");
          else if (m_width && __builtin_popcountll(cmpBits) < m_width)
            bad(jb, "guard cmps narrower than the dispatch width");
          sawZero = true;
          break;
        }
        bad(jb, "flag written by something other than the guard: " +
                    fmt(m12, w));
        break;
      }
      if (!sawZero && k == (size_t)-1)
        bad(jb, "no guard sequence before it");
    }
    return fails;
  }
};

static bool readFile(const char *p, std::vector<uint8_t> &d) {
  std::ifstream f(p, std::ios::binary);
  if (!f)
    return false;
  d.assign(std::istreambuf_iterator<char>(f), {});
  return true;
}

static bool writeFile(const std::string &p, const void *d, size_t n) {
  std::ofstream f(p, std::ios::binary);
  f.write((const char *)d, (std::streamsize)n);
  return (bool)f;
}

static int usage() {
  fprintf(stderr,
          "usage: gen11to12 [--simd N] [-o out.bin] [--asm11 f] [--asm12 f]\n"
          "                 [--quiet] in.krn\n"
          "Translate a Gen11 (ICL) EU kernel binary into Gen12 (TGL).\n"
          "Prints a one-line report; exit status 0 on success.\n");
  return 2;
}

static std::string reportLine(const Report &r, bool ok, const char *in) {
  char buf[1024];
  snprintf(buf, sizeof buf,
           "%s%s %s in=%d/%zuB out=%d/%zuB sends=%d wait=%d a0sfid=%d "
           "jmpi=%d+%d(u%d,w%d,rt%d,W%d) fdiv=%d/%d%s pow=%d/%d nf=%d dead=%d ltemp=%d wa:first=%d acc=%d eot=%d arf=%d fused=%d/%d/%d/%d/%d warn=%zu "
           "err=%zu\n",
           ok ? "OK  " : "FAIL", r.verified ? "" : " (unverified)", in, r.instsIn, r.bytesIn, r.instsOut,
           r.bytesOut, r.sendsMerged, r.waitsToSyncBar, r.a0ExDescSfids,
           r.jmpiPredToGoto, r.jmpiUncondToGoto, r.jmpiUniform, r.jmpiWidened,
           r.jipRetargets, r.cfWidth, r.fdivLowered, r.fdivScratch, r.indirectBounded ? "(ind)" : "",
           r.powLowered, r.powScratch, r.nfRetyped, r.deadDropped, r.liveTemps,
           r.waFirstInst, r.waAccClear, r.waEotSync, r.arfRegDist1, r.waFusedSegments, r.waFusedGuarded, r.waFusedUnguarded, r.waFusedSaves, r.waFusedHarmless,
           r.warnings.size(), r.errors.size());
  return buf;
}

static bool translateBits(const void *bits, size_t len, int simd, std::vector<uint8_t> &obits,
                          Report &r, std::string *s11, std::string *s12) {
  try {
    Translator t(simd, r);
    return t.run(bits, len, obits, s11, s12);
  } catch (const std::exception &e) {
    r.errors.push_back(std::string("exception: ") + e.what());
  }
  return false;
}

} // namespace

// Library entry point (used by the compiler-plugin wrapper). Translates one Gen11 kernel; returns 1
// when the Gen12 result was produced and passed every verification step, else 0. On success *out
// (malloc'd, *outLen bytes) holds the Gen12 kernel; *log (malloc'd, may be null) gets the report
// line plus errors and warnings. Free both with free().
extern "C" __attribute__((visibility("default"))) int
xlat_gen11_to_gen12(const void *in, size_t inLen, int simd, void **out, size_t *outLen, char **log) {
  Report r;
  std::vector<uint8_t> obits;
  bool ok = translateBits(in, inLen, simd, obits, r, nullptr, nullptr);
  if (out)
    *out = nullptr;
  if (outLen)
    *outLen = 0;
  if (ok && out && outLen) {
    *out = malloc(obits.size());
    memcpy(*out, obits.data(), obits.size());
    *outLen = obits.size();
  }
  if (log) {
    std::string l = reportLine(r, ok, "kernel");
    for (auto &e : r.errors)
      l += "  error: " + e + "\n";
    for (auto &w : r.warnings)
      l += "  warning: " + w + "\n";
    *log = strdup(l.c_str());
  }
  return ok ? 1 : 0;
}

#ifndef XLAT_NO_MAIN
int main(int argc, char **argv) {
  int simd = 0;
  bool quiet = false;
  std::string out, a11, a12;
  const char *in = nullptr;
  for (int a = 1; a < argc; a++) {
    std::string s = argv[a];
    if (s == "--simd" && a + 1 < argc)
      simd = atoi(argv[++a]);
    else if (s == "-o" && a + 1 < argc)
      out = argv[++a];
    else if (s == "--asm11" && a + 1 < argc)
      a11 = argv[++a];
    else if (s == "--asm12" && a + 1 < argc)
      a12 = argv[++a];
    else if (s == "--quiet")
      quiet = true;
    else if (s[0] == '-' || in)
      return usage();
    else
      in = argv[a];
  }
  if (!in)
    return usage();

  std::vector<uint8_t> bits, obits;
  if (!readFile(in, bits)) {
    fprintf(stderr, "%s: cannot read\n", in);
    return 2;
  }
  Report r;
  std::string s11, s12;
  bool ok = translateBits(bits.data(), bits.size(), simd, obits, r,
                          a11.empty() ? nullptr : &s11, a12.empty() ? nullptr : &s12);
  if (!a11.empty())
    writeFile(a11, s11.data(), s11.size());
  if (!a12.empty() && !s12.empty())
    writeFile(a12, s12.data(), s12.size());
  if (ok && !out.empty())
    writeFile(out, obits.data(), obits.size());

  fputs(reportLine(r, ok, in).c_str(), stdout);
  if (!quiet) {
    for (auto &e : r.errors)
      printf("  error: %s\n", e.c_str());
    for (auto &w : r.warnings)
      printf("  warning: %s\n", w.c_str());
  }
  return ok ? 0 : 1;
}
#endif
