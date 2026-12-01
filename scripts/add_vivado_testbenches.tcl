# Attach self-contained behavioral testbenches to the currently open project.
# Safe to source again; existing design sources and bitstreams are unchanged.
set mazebits_sim_repo [file normalize [file join [file dirname [info script]] ..]]

proc mazebits_add_simulations {repo} {
    if {[current_project -quiet] eq ""} { error "Open the MazeBits project first" }
    set suites {
        sim_navigation tb_maze_navigation {maze_navigation.v}
        sim_buttons tb_button_conditioner {button_conditioner.v}
        sim_editor tb_maze_editor {maze_editor.v}
        sim_board_controls tb_navigation_top {button_conditioner.v maze_editor.v maze_navigation.v maze_navigation_vga.v mazebits_navigation_top.v}
        sim_vga tb_navigation_vga {maze_navigation_vga.v}
    }
    foreach {name top modules} $suites {
        set files {}
        foreach module $modules { lappend files [file join $repo rtl $module] }
        lappend files [file join $repo tb ${top}.sv]
        foreach path $files {
            if {![file isfile $path]} { error "Missing simulation source: $path" }
        }
        if {[llength [get_filesets -quiet $name]] == 0} { create_fileset -simset $name }
        set fs [get_filesets $name]
        # Do not inherit sources_1: the board-control bench defines CNN stubs.
        set_property SOURCE_SET {} $fs
        set existing [get_files -quiet -of_objects $fs]
        foreach path $files {
            if {[lsearch -exact $existing $path] < 0} { add_files -fileset $name -norecurse $path }
        }
        set_property top $top $fs
        set_property top_auto_set false $fs
        set_property xsim.simulate.runtime all $fs
    }
    current_fileset -simset [get_filesets sim_navigation]
    puts "MazeBits: five simulation sets ready; sim_navigation is active."
}

mazebits_add_simulations $mazebits_sim_repo
