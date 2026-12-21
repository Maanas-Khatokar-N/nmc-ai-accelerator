# ============================================================================
# Generate all implementation reports for the NMC accelerator (PYNQ-Z2)
#
# Usage (Vivado Tcl console, project open):
#   open_run impl_1                                  ;# optional, done automatically if nothing is open
#   source <repo>/fpga/vivado/scripts/generate_reports.tcl
#
# Output: <repo>/fpga/vivado/reports/   (set report_dir before sourcing to write somewhere else)
#   summary.md              key numbers (clock, WNS/WHS, LUT/FF/BRAM/DSP, power) as a README-ready table
#   utilization.txt         device-level resource use
#   utilization_hier.txt    resource use per module (banks, NMC units, PE arrays, post-proc, ...)
#   ram_utilization.txt     BRAM / LUTRAM breakdown
#   timing_summary.txt      WNS/TNS/WHS/THS, per-clock summary, worst paths
#   timing_worst_paths.txt  20 worst setup paths with full detail
#   clocks.txt              clock definitions and frequencies
#   clock_interaction.txt   clock-domain crossings
#   power.txt               on-chip power estimate (vectorless, default activity)
#   drc.txt                 design rule checks
#   methodology.txt         UltraFast methodology checks
#   route_status.txt        routing completeness
#   timing_endpoints.txt    only if timing fails: failing endpoints grouped by register
# ============================================================================

set script_dir [file dirname [file normalize [info script]]]
if {![info exists report_dir]} {
    set report_dir [file normalize [file join $script_dir .. reports]]
}
file mkdir $report_dir

# ---- make sure the routed implementation is the open design ----
if {[catch {current_design} cur]} {
    puts "No design open: opening impl_1 ..."
    open_run impl_1
    set cur [current_design]
}
if {$cur ne "impl_1"} {
    puts "WARNING: open design is '$cur', not impl_1. Reports are for the open design."
    puts "         For final numbers run: close_design; open_run impl_1"
}

proc rpt_path {name} {
    global report_dir
    return [file join $report_dir $name]
}

proc save {name text} {
    set fh [open [rpt_path $name] w]
    puts $fh $text
    close $fh
    puts "  wrote $name"
}

# Find a row of a report_utilization table and return {used available util%}.
# Works with and without the 'Prohibited' column (it differs between Vivado versions).
proc util_row {text site} {
    foreach line [split $text "\n"] {
        set cells {}
        foreach c [split $line "|"] { lappend cells [string trim $c] }
        if {[llength $cells] < 5} continue
        set label [string trimright [lindex $cells 1] "*"]
        if {[string trim $label] eq $site} {
            set n [llength $cells]
            # cells: {} site used fixed [prohibited] available util {}
            return [list [lindex $cells 2] [lindex $cells [expr {$n - 3}]] [lindex $cells [expr {$n - 2}]]]
        }
    }
    return [list - - -]
}

puts "Writing reports to $report_dir"

# ---- utilization ----
set util_txt [report_utilization -return_string]
save utilization.txt $util_txt
report_utilization -hierarchical -hierarchical_depth 6 -file [rpt_path utilization_hier.txt]
puts "  wrote utilization_hier.txt"
report_ram_utilization -file [rpt_path ram_utilization.txt]
puts "  wrote ram_utilization.txt"

# ---- timing ----
set ts_txt [report_timing_summary -max_paths 10 -report_unconstrained -warn_on_violation -return_string]
save timing_summary.txt $ts_txt
report_timing -delay_type max -max_paths 20 -nworst 1 -sort_by slack -input_pins -file [rpt_path timing_worst_paths.txt]
puts "  wrote timing_worst_paths.txt"
report_clocks -file [rpt_path clocks.txt]
puts "  wrote clocks.txt"
report_clock_interaction -file [rpt_path clock_interaction.txt]
puts "  wrote clock_interaction.txt"

# ---- power / checks ----
set pwr_txt [report_power -return_string]
save power.txt $pwr_txt
report_drc -file [rpt_path drc.txt]
puts "  wrote drc.txt"
report_methodology -file [rpt_path methodology.txt]
puts "  wrote methodology.txt"
report_route_status -file [rpt_path route_status.txt]
puts "  wrote route_status.txt"

# ---- key numbers ----
# Design timing summary row: WNS TNS TNS_fail TNS_total WHS THS THS_fail THS_total ...
set wns NA; set tns NA; set whs NA; set ths NA
regexp {WNS\(ns\)\s+TNS\(ns\)[^\n]*\n[ \t-]+\n\s*(\S+)\s+(\S+)\s+\S+\s+\S+\s+(\S+)\s+(\S+)} $ts_txt -> wns tns whs ths

set power NA; set dyn NA; set stat NA
regexp {Total On-Chip Power \(W\)\s*\|\s*([0-9.]+)} $pwr_txt -> power
regexp {Dynamic \(W\)\s*\|\s*([0-9.]+)} $pwr_txt -> dyn
regexp {Device Static \(W\)\s*\|\s*([0-9.]+)} $pwr_txt -> stat

set rows {}
foreach {label site} {
    "LUT"          "Slice LUTs"
    "  LUT as logic"  "LUT as Logic"
    "  LUT as memory" "LUT as Memory"
    "Flip-flops"   "Slice Registers"
    "BRAM (36 Kb tiles)" "Block RAM Tile"
    "DSP48E1"      "DSPs"
} {
    lassign [util_row $util_txt $site] used avail pct
    lappend rows [format "| %-18s | %8s | %9s | %6s %% |" $label $used $avail $pct]
}

# Clocks: period, and Fmax estimate from the worst setup slack in that clock group
set clk_rows {}
foreach clk [get_clocks] {
    set per [get_property PERIOD $clk]
    if {$per eq "" || $per <= 0} continue
    set mhz [format %.2f [expr {1000.0 / $per}]]
    set p [get_timing_paths -delay_type max -max_paths 1 -nworst 1 -group $clk]
    if {[llength $p]} {
        set slk [get_property SLACK $p]
        if {$slk ne "" && ($per - $slk) > 0} {
            set fmax [format %.1f [expr {1000.0 / ($per - $slk)}]]
            set slk [format %.3f $slk]
        } else { set fmax "-"; set slk "-" }
    } else { set fmax "-"; set slk "-" }
    lappend clk_rows [format "| %-16s | %8s ns | %8s MHz | %8s ns | %8s MHz |" $clk [format %.3f $per] $mhz $slk $fmax]
}

set md {}
lappend md "# Implementation summary"
lappend md ""
lappend md "- Design: [current_design]   Part: [get_property PART [current_design]]   Vivado: [version -short]"
lappend md "- Generated: [clock format [clock seconds] -format {%Y-%m-%d %H:%M}]"
lappend md ""
lappend md "## Timing"
lappend md ""
lappend md "| WNS (ns) | TNS (ns) | WHS (ns) | THS (ns) |"
lappend md "|---:|---:|---:|---:|"
lappend md "| $wns | $tns | $whs | $ths |"
lappend md ""
lappend md "| Clock            |     Period    |      Freq      | Worst slack   | Fmax (est.)    |"
lappend md "|------------------|--------------:|---------------:|--------------:|---------------:|"
foreach r $clk_rows { lappend md $r }
lappend md ""
lappend md "Fmax (est.) = 1 / (period - worst setup slack); a rough guide, re-run implementation to confirm."
lappend md ""
lappend md "## Resources"
lappend md ""
lappend md "| Resource           |     Used | Available |  Util %  |"
lappend md "|--------------------|---------:|----------:|---------:|"
foreach r $rows { lappend md $r }
lappend md ""
lappend md "## Power (vectorless estimate)"
lappend md ""
lappend md "| Total (W) | Dynamic (W) | Static (W) |"
lappend md "|---:|---:|---:|"
lappend md "| $power | $dyn | $stat |"
save summary.md [join $md "\n"]

# ---- failing endpoints, only when timing is not met ----
if {[string is double -strict $wns] && $wns < 0} {
    puts "WNS < 0: grouping failing endpoints ..."
    source [file join $script_dir timing_endpoints.tcl]
} elseif {[file exists [rpt_path timing_endpoints.txt]]} {
    file delete [rpt_path timing_endpoints.txt]   ;# stale result from an older failing run
}

puts "------------------------------------------"
puts "Reports done: $report_dir"
puts "WNS $wns ns, WHS $whs ns, power $power W"
puts "------------------------------------------"
