// IrisXeProbe: first GPU experiment for the Iris Xe (Tiger Lake Gen12, 8086:9A49) on macOS.
//
// A passive probe, loaded only by the test OpenCore on the IRISXE partition. It matches the iGPU in its own
// IOMatchCategory (so the VESA framebuffer and everything else keep matching as before), reads PCI config
// space and a fixed list of MMIO registers, logs them (kernel log, prefix "IrisXeProbe:") and publishes them
// as properties on its own registry entry (`ioreg -r -c IrisXeProbe -l -w0`). It never opens the device.
//
// The only MMIO writes are the standard forcewake request/release (what every Intel driver does first,
// i915 fw_domain_get/put): FORCEWAKE_GT 0xa188 and FORCEWAKE_RENDER 0xa278, masked bit 0. They are needed
// because the fuse registers (0x9118..0x9140: slices/DSS/EU/VDBOX, the values Apple's ICL driver misreads
// into "Unsupported ICL Sku") sit in the GT forcewake domain and read 0 while the GT sleeps.
//
// Boot-arg irisxeprobe=N: 0 = do nothing, 1 = reads only (no MMIO writes), 2 = reads + forcewake (default).
// Register addresses: Linux i915 (ext/linux/drivers/gpu/drm/i915: i915_reg.h, gt/intel_gt_regs.h,
// intel_uncore.c __gen12_fw_ranges, display/*.h).

#include <IOKit/IOService.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOMemoryDescriptor.h>
#include <IOKit/pci/IOPCIDevice.h>
#include <libkern/c++/OSDictionary.h>
#include <libkern/c++/OSNumber.h>
#include <libkern/c++/OSString.h>
#include <pexpert/pexpert.h>

#define LOG(fmt, ...) IOLog("IrisXeProbe: " fmt "\n", ##__VA_ARGS__)

class IrisXeProbe : public IOService {
  OSDeclareDefaultStructors(IrisXeProbe)
public:
  IOService *probe(IOService *provider, SInt32 *score) override;
  bool start(IOService *provider) override;
  void stop(IOService *provider) override;
private:
  void readConfig(IOPCIDevice *pci, OSDictionary *out);
  void readMmio(volatile uint8_t *mmio, uint64_t len, bool withForcewake, OSDictionary *out);
};

OSDefineMetaClassAndStructors(IrisXeProbe, IOService)

namespace {

// Tiger Lake device ids (i915 INTEL_TGL_IDS); the probe refuses anything else, read from config space
// (the "device-id" property can be spoofed by DeviceProperties).
const uint16_t kTglIds[] = {0x9A40, 0x9A49, 0x9A59, 0x9A60, 0x9A68, 0x9A70, 0x9A78,
                            0x9AC0, 0x9AC9, 0x9AD9, 0x9AF8};

enum Domain : uint8_t { AON, GT, RENDER, DISP };

struct Reg { uint32_t off; Domain dom; const char *name; };

// Every offset is < 2 MB (BAR0 GTTMMADR is 16 MB: registers, then the GGTT). AON = always-on range per
// __gen12_fw_ranges (0xb00-0x1fff, 0x40000-0x1bffff); GT/RENDER = forcewake domains; DISP = display
// (read only when DC5/DC6 is off).
const Reg kRegs[] = {
  // always on
  {0x000d00, AON, "RPM_CONFIG0"},                 // crystal clock / timestamp base
  {0x000d84, AON, "FORCEWAKE_ACK_RENDER"},
  {0x130044, AON, "FORCEWAKE_ACK_GT"},
  {0x138060, AON, "GT_CORE_STATUS"},              // RC state
  {0x13805c, AON, "GT_THREAD_STATUS"},
  {0x138064, AON, "GT_SLICE_INFO"},
  {0x1381b4, AON, "GEN12_RPSTAT1"},               // current GT frequency
  {0x145948, AON, "GT_PERF_STATUS"},              // MCHBAR mirror; these three are read by Apple's
  {0x145994, AON, "RP_STATE_LIMITS"},             //   IntelAccelerator::getGPUInfo (frequencies)
  {0x145998, AON, "RP_STATE_CAP"},                // RP0/RP1/RPn
  {0x1080c0, AON, "DSMBASE"},                     // stolen memory base
  {0x108100, AON, "GSMBASE"},                     // GTT stolen base
  // GT domain (fuses read by Apple's getGPUInfo: 0x9120/9134/9138/913c/9140; RC6 control)
  {0x009118, GT, "MIRROR_FUSE3"},
  {0x009120, GT, "FUSE2"},                        // getGPUInfo reads it as the SKU fuse
  {0x009134, GT, "EU_DISABLE"},
  {0x009138, GT, "GT_SLICE_ENABLE"},
  {0x00913c, GT, "GT_DSS_ENABLE"},                // Gen11 reads this as SUBSLICE_DISABLE
  {0x009140, GT, "VEBOX_VDBOX_DISABLE"},
  {0x00a090, GT, "RC_CONTROL"},
  {0x00a094, GT, "RC_STATE"},
  {0x00a01c, GT, "RPSTAT1"},
  // render engine (ring state left by firmware; expected idle/zero)
  {0x002030, RENDER, "RCS_RING_TAIL"},
  {0x002034, RENDER, "RCS_RING_HEAD"},
  {0x00203c, RENDER, "RCS_RING_CTL"},
  {0x002080, RENDER, "RCS_HWS_PGA"},
  {0x00209c, RENDER, "RCS_MI_MODE"},
  {0x00229c, RENDER, "RCS_MODE_GEN7"},
  {0x002234, RENDER, "RCS_EXECLIST_STATUS_LO"},
  {0x002238, RENDER, "RCS_EXECLIST_STATUS_HI"},
  {0x014800, RENDER, "RCU_MODE"},
  // display (what the firmware's GOP set up for the panel)
  {0x045400, DISP, "PWR_WELL_CTL1"},
  {0x045404, DISP, "PWR_WELL_CTL2"},
  {0x060000, DISP, "TRANS_HTOTAL_A"},
  {0x06000c, DISP, "TRANS_VTOTAL_A"},
  {0x06001c, DISP, "PIPESRC_A"},
  {0x060400, DISP, "TRANS_DDI_FUNC_CTL_A"},
  {0x070008, DISP, "TRANSCONF_A"},
  {0x070180, DISP, "PLANE_CTL_1_A"},
  {0x070188, DISP, "PLANE_STRIDE_1_A"},
  {0x070190, DISP, "PLANE_SIZE_1_A"},
  {0x07019c, DISP, "PLANE_SURF_1_A"},
  {0x064000, DISP, "DDI_BUF_CTL_A"},
  {0x0c7200, DISP, "PP_STATUS"},
  {0x0c7204, DISP, "PP_CONTROL"},
};

const uint32_t kDcStateEn = 0x045504;   // DC_STATE_EN; bits 1:0 = DC5/DC6 enable
const uint32_t kFpgaDbg = 0x042300;     // bit 31: an MMIO access hit an unclaimed register
const uint32_t kFwGt = 0x00a188, kFwAckGt = 0x130044;
const uint32_t kFwRender = 0x00a278, kFwAckRender = 0x000d84;
const uint32_t kMmioNeeded = 0x200000;

inline uint32_t rd(volatile uint8_t *mmio, uint32_t off) {
  return *reinterpret_cast<volatile uint32_t *>(mmio + off);
}
inline void wr(volatile uint8_t *mmio, uint32_t off, uint32_t v) {
  *reinterpret_cast<volatile uint32_t *>(mmio + off) = v;
}

void put(OSDictionary *d, const char *key, uint64_t v, unsigned bits = 32) {
  if (!d) return;
  OSNumber *n = OSNumber::withNumber(v, bits);
  if (n) { d->setObject(key, n); n->release(); }
}

// Masked forcewake handshake (i915 fw_domain_get/put, FORCEWAKE_KERNEL = bit 0, 50 ms ack timeout).
// Returns true once the ack bit reads `want`.
bool waitAck(volatile uint8_t *mmio, uint32_t ack, bool want) {
  for (int i = 0; i < 5000; i++) {
    if (((rd(mmio, ack) & 1) != 0) == want) return true;
    IODelay(10);
  }
  return false;
}

} // namespace

IOService *IrisXeProbe::probe(IOService *provider, SInt32 *score) {
  uint32_t mode = 2;
  PE_parse_boot_argn("irisxeprobe", &mode, sizeof(mode));
  if (mode == 0) { LOG("disabled by irisxeprobe=0"); return nullptr; }
  IOPCIDevice *pci = OSDynamicCast(IOPCIDevice, provider);
  if (!pci) return nullptr;
  uint16_t ven = pci->configRead16(kIOPCIConfigVendorID), dev = pci->configRead16(kIOPCIConfigDeviceID);
  bool tgl = false;
  for (uint16_t id : kTglIds) tgl |= dev == id;
  if (ven != 0x8086 || !tgl) { LOG("not a Tiger Lake iGPU (%04x:%04x), ignoring", ven, dev); return nullptr; }
  return IOService::probe(provider, score);
}

void IrisXeProbe::readConfig(IOPCIDevice *pci, OSDictionary *out) {
  struct { uint8_t off; uint8_t size; const char *name; } cfg[] = {
    {0x00, 2, "vendor"}, {0x02, 2, "device"}, {0x04, 2, "command"}, {0x06, 2, "status"},
    {0x08, 1, "revision"}, {0x2c, 2, "subsys_vendor"}, {0x2e, 2, "subsys_id"},
    {0x10, 4, "bar0_lo"}, {0x14, 4, "bar0_hi"}, {0x18, 4, "bar2_lo"}, {0x1c, 4, "bar2_hi"},
    {0x50, 2, "GGC"},          // GMCH graphics control: stolen size (15:8), GTT size (7:6)
    {0x62, 1, "MSAC"},         // aperture size
    {0xc0, 4, "BDSM_lo"}, {0xc4, 4, "BDSM_hi"},   // Gen11+ base of data stolen memory
    {0xfc, 4, "ASLS"},         // ACPI OpRegion address
  };
  for (auto &c : cfg) {
    uint32_t v = c.size == 1 ? pci->configRead8(c.off) : c.size == 2 ? pci->configRead16(c.off)
                                                                      : pci->configRead32(c.off);
    LOG("cfg %-14s 0x%02x = 0x%08x", c.name, c.off, v);
    put(out, c.name, v);
  }
}

void IrisXeProbe::readMmio(volatile uint8_t *mmio, uint64_t len, bool withForcewake, OSDictionary *out) {
  uint32_t dbg0 = rd(mmio, kFpgaDbg);
  uint32_t dc = rd(mmio, kDcStateEn);
  bool displayOk = (dc & 3) == 0;
  LOG("mmio len 0x%llx FPGA_DBG 0x%08x DC_STATE_EN 0x%08x (display reads %s)", len, dbg0, dc,
      displayOk ? "on" : "skipped: DC5/DC6 enabled");
  put(out, "FPGA_DBG_before", dbg0);
  put(out, "DC_STATE_EN", dc);

  // pass 1: no writes at all
  OSDictionary *raw = OSDictionary::withCapacity(64);
  for (auto &r : kRegs) {
    if (r.dom == DISP && !displayOk) continue;
    uint32_t v = rd(mmio, r.off);
    LOG("raw %-24s 0x%06x = 0x%08x", r.name, r.off, v);
    put(raw, r.name, v);
  }
  if (out && raw) out->setObject("mmio_raw", raw);
  if (raw) raw->release();

  // pass 2: GT + render held awake by forcewake
  if (withForcewake) {
    bool gtClear = waitAck(mmio, kFwAckGt, false), rcClear = waitAck(mmio, kFwAckRender, false);
    wr(mmio, kFwGt, 0x00010001);
    wr(mmio, kFwRender, 0x00010001);
    bool gtAck = waitAck(mmio, kFwAckGt, true), rcAck = waitAck(mmio, kFwAckRender, true);
    LOG("forcewake: ack clear before gt=%d render=%d; ack set gt=%d render=%d", gtClear, rcClear, gtAck, rcAck);
    put(out, "fw_gt_ack", gtAck, 8);
    put(out, "fw_render_ack", rcAck, 8);
    OSDictionary *fw = OSDictionary::withCapacity(32);
    for (auto &r : kRegs) {
      if (r.dom != GT && r.dom != RENDER && r.dom != AON) continue;
      uint32_t v = rd(mmio, r.off);
      LOG("fw  %-24s 0x%06x = 0x%08x", r.name, r.off, v);
      put(fw, r.name, v);
    }
    wr(mmio, kFwRender, 0x00010000);
    wr(mmio, kFwGt, 0x00010000);
    bool gtRel = waitAck(mmio, kFwAckGt, false), rcRel = waitAck(mmio, kFwAckRender, false);
    LOG("forcewake released: ack clear gt=%d render=%d", gtRel, rcRel);
    put(out, "fw_released", gtRel && rcRel, 8);
    if (out && fw) out->setObject("mmio_forcewake", fw);
    if (fw) fw->release();
  }

  uint32_t dbg1 = rd(mmio, kFpgaDbg);
  LOG("FPGA_DBG after 0x%08x%s", dbg1, (dbg1 & 0x80000000u) ? " (some access was unclaimed)" : "");
  put(out, "FPGA_DBG_after", dbg1);
}

bool IrisXeProbe::start(IOService *provider) {
  if (!IOService::start(provider)) return false;
  IOPCIDevice *pci = OSDynamicCast(IOPCIDevice, provider);
  if (!pci) return false;
  uint32_t mode = 2;
  PE_parse_boot_argn("irisxeprobe", &mode, sizeof(mode));
  LOG("start, mode %u (1 = reads only, 2 = reads + forcewake)", mode);

  OSDictionary *out = OSDictionary::withCapacity(48);
  put(out, "mode", mode);
  readConfig(pci, out);

  uint16_t cmd = pci->configRead16(kIOPCIConfigCommand);
  if (!(cmd & kIOPCICommandMemorySpace)) {
    LOG("memory decoding off (command 0x%04x), skipping MMIO", cmd);
  } else if (IOMemoryMap *map = pci->mapDeviceMemoryWithRegister(kIOPCIConfigBaseAddress0)) {
    uint64_t len = map->getLength();
    volatile uint8_t *mmio = reinterpret_cast<volatile uint8_t *>(map->getVirtualAddress());
    if (!mmio || len < kMmioNeeded) LOG("BAR0 map too small (0x%llx)", len);
    else readMmio(mmio, len, mode >= 2, out);
    map->release();
  } else {
    LOG("BAR0 map failed");
  }

  if (out) { setProperty("IrisXeProbe", out); out->release(); }
  LOG("done");
  return true;
}

void IrisXeProbe::stop(IOService *provider) {
  IOService::stop(provider);
}
